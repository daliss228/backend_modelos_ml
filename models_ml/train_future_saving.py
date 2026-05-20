import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================
# Cargar dataset
# =========================
file_path = 'sample_data/data/personal_finance_tracker_dataset.csv'
df = pd.read_csv(file_path)

# =========================
# Seleccionar aleatoriamente el 20% de los usuarios
# =========================
np.random.seed(1996)  # para reproducibilidad
unique_users = df['user_id'].unique()
sample_users = np.random.choice(unique_users, size=int(0.2*len(unique_users)), replace=False)

# Filtrar todos los registros de los usuarios seleccionados
df_sample = df[df['user_id'].isin(sample_users)].copy()

# =========================
# Preparar features y target
# =========================
df_sample['savings_this_month'] = (df_sample['monthly_income'] - df_sample['monthly_expense_total']).clip(lower=0)
df_sample['date'] = pd.to_datetime(df_sample['date'])
df_sample['year'] = df_sample['date'].dt.year
df_sample['month'] = df_sample['date'].dt.month

X = df_sample[['monthly_income','monthly_expense_total','year','month']]
y = df_sample['savings_this_month']

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Entrenar Random Forest
# =========================
model = RandomForestRegressor(n_estimators=200, random_state=1996)
model.fit(X_scaled, y)

print(f"Modelo entrenado con {len(sample_users)} usuarios ({len(df_sample)} registros).")

# Dividir en train/test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=1996)

# Entrenar modelo (ya lo hiciste, aquí solo para consistencia)
model = RandomForestRegressor(n_estimators=200, random_state=1996)
model.fit(X_train, y_train)

# Predicciones
y_pred = model.predict(X_test)

# Métricas
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"R²: {r2:.3f}")
print(f"MAE: {mae:.2f}")
#print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")

# =========================
# Usuario ficticio
# =========================
fictitious_user = pd.DataFrame({
    'monthly_income': [1600, 1600, 1600, 1600, 1600, 1600],
    'monthly_expense_total': [1100, 1500, 1700, 1700, 1700, 1700],
    'year': [2026] * 6,
    'month': [6, 7, 8, 9, 10, 11]
})

# =========================
# Validación de patrón de ahorro
# =========================
if not any(fictitious_user['monthly_income'] > fictitious_user['monthly_expense_total']):
    raise ValueError("Con el patrón de consumo actual del usuario no es posible generar ahorro.")

# =========================
# Objetivo de ahorro
# =========================
savings_goal = 6000

# =========================
# Simulación usando modelo Random Forest
# =========================
accumulated_savings = 0
month_counter = 0
records = []
pattern_length = len(fictitious_user)

while accumulated_savings < savings_goal:
    idx = month_counter % pattern_length
    income = fictitious_user['monthly_income'].iloc[idx]
    expense = fictitious_user['monthly_expense_total'].iloc[idx]

    # Crear vector de características y escalar
    X_new = np.array([[income, expense, fictitious_user['year'].iloc[idx], fictitious_user['month'].iloc[idx]]])
    X_new_scaled = scaler.transform(X_new)

    # Predicción de ahorro usando el modelo
    savings = max(model.predict(X_new_scaled)[0], 0)

    accumulated_savings += savings
    month_counter += 1

    # Guardar registro por mes
    records.append({
        'month': month_counter,
        'monthly_income': income,
        'monthly_expense_total': expense,
        'predicted_savings': savings,
        'total_savings': accumulated_savings
    })

# =========================
# Convertir a tabla
# =========================
df_projection = pd.DataFrame(records)

# =========================
# Resultados
# =========================
goal_reached = df_projection[df_projection['total_savings'] >= savings_goal].iloc[0]
print(
    f"Objetivo de ${savings_goal} alcanzado en el mes {goal_reached['month']} con ahorro acumulado ${goal_reached['total_savings']:.2f}")
print(df_projection)

# =========================
# Gráfico de evolución
# =========================
plt.figure(figsize=(10, 5))
plt.plot(df_projection['month'], df_projection['total_savings'], marker='o', label='Ahorro acumulado')
plt.bar(df_projection['month'], df_projection['predicted_savings'], alpha=0.3, label='Ahorro mensual')
plt.axhline(y=savings_goal, color='r', linestyle='--', label='Objetivo de ahorro')
plt.xlabel("Mes")
plt.ylabel("Ahorro acumulado ($)")
plt.title("Proyección de ahorro usando modelo Random Forest")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()