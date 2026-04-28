import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.visualization.scatter import Scatter
import matplotlib.pyplot as plt
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# -----------------------------
# 1. Load Data & Train ML Model
# -----------------------------
print("Loading real BDG2 dataset for Machine Learning training...")
if os.path.exists('bdg2_metadata.csv'):
    df_meta = pd.read_csv('bdg2_metadata.csv')
else:
    raise FileNotFoundError("Could not find bdg2_metadata.csv.")

# Clean data: drop rows without EUI (Energy Use Intensity)
df_train = df_meta.dropna(subset=['eui']).copy()

# Remove commas from EUI and convert to numeric
df_train['eui'] = df_train['eui'].astype(str).str.replace(',', '')
df_train['eui'] = pd.to_numeric(df_train['eui'], errors='coerce')
df_train = df_train.dropna(subset=['eui'])

# Convert sqm to numeric in case it's string
df_train['sqm'] = pd.to_numeric(df_train['sqm'], errors='coerce')
df_train = df_train.dropna(subset=['sqm'])

print(f"Training Random Forest on {len(df_train)} buildings...")
X = df_train[['sqm', 'yearbuilt', 'primaryspaceusage']]
y = df_train['eui']

# Build ML Pipeline
numeric_features = ['sqm', 'yearbuilt']
numeric_transformer = SimpleImputer(strategy='median')

categorical_features = ['primaryspaceusage']
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

ml_model = Pipeline(steps=[('preprocessor', preprocessor),
                           ('regressor', RandomForestRegressor(n_estimators=50, random_state=42))])

ml_model.fit(X, y)
print("Machine Learning Model Trained Successfully!")

# -----------------------------
# 2. Pick a Target Building
# -----------------------------
# We will optimize strategies for the first building in our dataset
target_building = df_meta.iloc[0]
b_id = target_building.get('building_id', 'Unknown')
b_features = {
    'sqm': float(target_building.get('sqm', 1000)),
    'yearbuilt': float(target_building.get('yearbuilt', 2000)),
    'primaryspaceusage': target_building.get('primaryspaceusage', 'Office')
}
print(f"Optimizing for Target Building: {b_id} | Features: {b_features}")

# -----------------------------
# 3. Define Hybrid Problem
# -----------------------------
class HybridEnergyProblem(ElementwiseProblem):

    def __init__(self, building_features, trained_ml_model):
        self.b_features = building_features
        
        # Phase 1: ML Model predicts baseline annual EUI (kWh/sqm/year)
        predicted_annual_eui = trained_ml_model.predict(pd.DataFrame([self.b_features]))[0]
        
        # Convert annual EUI to Daily Baseline Energy (kWh/day)
        self.ml_base_energy_daily = (predicted_annual_eui * self.b_features['sqm']) / 365.0
        
        super().__init__(
            n_var=5,
            n_obj=3,
            n_ieq_constr=0,
            xl=np.array([18.0, 10.0, 0.0, 0.1, 5.0]),     # lower bounds [T_set, P_alloc, R_frac, WWR, Insul]
            xu=np.array([26.0, 100.0, 1.0, 0.9, 30.0])    # upper bounds [T_set, P_alloc, R_frac, WWR, Insul]
        )

    def _evaluate(self, x, out, *args, **kwargs):
        temp, power, renewable, wwr, insul = x

        # Phase 2: Physics Adjustment based on Control Variables
        # The ML model gives us the baseline, now we alter it with our control strategy!

        # --- Building Envelope ---
        weather_load = self.b_features['sqm'] * 0.2  # Approx external cooling load (kW thermal)
        envelope_factor = max(0.1, 1.0 + (wwr * 0.5) - (insul * 0.02))
        actual_cooling_load = weather_load * envelope_factor  # kW thermal after envelope

        # --- HVAC System ---
        # COP (Coefficient of Performance) depends on setpoint and power allocation
        # Higher setpoint -> easier cooling -> higher COP
        # Higher power allocation -> oversized equipment -> slightly lower part-load COP
        cop = (2.0 + (temp - 18) * 0.25) * (1.0 - 0.002 * (power - 10))
        cop = max(cop, 1.0)  # COP cannot go below 1.0

        # Power allocation limits how much cooling the HVAC can deliver (kW)
        # If cooling load exceeds capacity, unmet load is handled by auxiliary (less efficient)
        hvac_capacity = power  # kW of cooling capacity
        if actual_cooling_load <= hvac_capacity:
            hvac_energy = actual_cooling_load / cop  # All handled by main HVAC
        else:
            # Main HVAC runs at capacity, auxiliary handles overflow at COP=1.0
            hvac_energy = hvac_capacity / cop + (actual_cooling_load - hvac_capacity) / 1.0

        # ----------- Objective 1: Minimize Energy Consumption (kWh/day) -----------
        # ML baseline + physics-adjusted HVAC energy (convert kW to kWh with 24h operation)
        total_energy = self.ml_base_energy_daily + hvac_energy * 24

        # ----------- Objective 2: Minimize Cost (USD/day) -----------
        grid_cost_per_kwh = 0.12
        renew_cost_per_kwh = 0.03  # Maintenance cost for renewable energy

        # Capital costs amortized over 10 years (3650 days)
        capital_cost_solar = renewable * 50000 / 3650   # Solar panels
        capital_cost_insul = insul * 200 / 3650          # Insulation material + labor
        capital_cost_windows = (1.0 - wwr) * 10000 / 3650  # Better glazing for smaller windows
        capital_cost_hvac = power * 500 / 3650           # Larger HVAC equipment costs more

        # Energy from grid vs renewables
        grid_energy = total_energy * (1 - renewable)
        renew_energy = total_energy * renewable
        operational_cost = grid_energy * grid_cost_per_kwh + renew_energy * renew_cost_per_kwh

        cost = operational_cost + capital_cost_solar + capital_cost_insul + \
               capital_cost_windows + capital_cost_hvac

        # ----------- Objective 3: Maximize System Efficiency -> Minimize -Efficiency -----------
        # Overall system efficiency = useful cooling delivered / total electrical energy consumed
        # This is the dimensionless energy efficiency ratio for the whole system
        if total_energy > 0:
            system_efficiency = (actual_cooling_load * 24) / total_energy
        else:
            system_efficiency = 0.0

        # pymoo minimizes -> negate to maximize efficiency
        neg_efficiency = -system_efficiency

        # Store results
        out["F"] = [total_energy, cost, neg_efficiency]

# -----------------------------
# 4. Run NSGA-II
# -----------------------------
print("\nStarting Hybrid ML-Physics NSGA-II Optimization...")
problem = HybridEnergyProblem(b_features, ml_model)

algorithm = NSGA2(pop_size=100)

result = minimize(
    problem,
    algorithm,
    termination=('n_gen', 100),
    seed=1,
    verbose=True
)

# -----------------------------
# 5. Plot 2D Pareto Front
# -----------------------------
print("Optimization finished. Generating Pareto front plots...")
plt.switch_backend('Agg')

# Extract the Pareto front objective values
energy = result.F[:, 0]
cost = result.F[:, 1]
efficiency = -result.F[:, 2]  # Negate back to positive efficiency for plotting

# Create a 1x3 grid of 2D scatter plots for perfect readability
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Energy vs Cost
axes[0].scatter(energy, cost, c='blue', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[0].set_xlabel("Energy Consumption (kWh/day)", fontweight='bold', fontsize=12)
axes[0].set_ylabel("Cost (USD/day)", fontweight='bold', fontsize=12)
axes[0].set_title("Trade-off: Energy vs Cost", fontweight='bold', fontsize=14)
axes[0].grid(True, linestyle='--', alpha=0.6)

# Plot 2: Cost vs Efficiency
axes[1].scatter(cost, efficiency, c='green', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[1].set_xlabel("Cost (USD/day)", fontweight='bold', fontsize=12)
axes[1].set_ylabel("System Efficiency Ratio", fontweight='bold', fontsize=12)
axes[1].set_title("Trade-off: Cost vs Efficiency", fontweight='bold', fontsize=14)
axes[1].grid(True, linestyle='--', alpha=0.6)

# Plot 3: Energy vs Efficiency
axes[2].scatter(energy, efficiency, c='red', alpha=0.7, edgecolors='k', linewidths=0.3)
axes[2].set_xlabel("Energy Consumption (kWh/day)", fontweight='bold', fontsize=12)
axes[2].set_ylabel("System Efficiency Ratio", fontweight='bold', fontsize=12)
axes[2].set_title("Trade-off: Energy vs Efficiency", fontweight='bold', fontsize=14)
axes[2].grid(True, linestyle='--', alpha=0.6)

plt.suptitle("Hybrid ML Pareto Front Trade-offs", fontsize=18, fontweight='bold', y=1.05)
plt.tight_layout()
plt.savefig("pareto_front_hybrid_2d.png", dpi=300, bbox_inches='tight')
print("2D Pareto front successfully saved to 'pareto_front_hybrid_2d.png'")

# -----------------------------
# 6. Plot 3D Pareto Front
# -----------------------------
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')

ax3d.scatter(energy, cost, efficiency, c='blue', marker='o', s=40, alpha=0.7)

ax3d.set_xlabel("Energy (kWh/day)", labelpad=15, fontweight='bold')
ax3d.set_ylabel("Cost (USD/day)", labelpad=15, fontweight='bold')
ax3d.set_zlabel("")
ax3d.set_title("Hybrid ML 3D Pareto Front\nEnergy vs Cost vs Efficiency", pad=20, fontsize=14, fontweight='bold')

ax3d.view_init(elev=25, azim=135)

ax3d.text2D(
    0.97, 0.50,
    "Efficiency (dimensionless)",
    transform=ax3d.transAxes,
    rotation=90,
    va='center',
    ha='center',
    fontsize=11,
    fontweight='bold'
)
fig3d.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.02)
plt.savefig("pareto_front_hybrid_3d.png", dpi=300, bbox_inches='tight')
print("3D Pareto front successfully saved to 'pareto_front_hybrid_3d.png'")
