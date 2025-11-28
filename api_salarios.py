from fastapi import FastAPI
from pandas import DataFrame
from joblib import load
 
app = FastAPI()
 
# Cargar tu pipeline completo
model = load("pipeline_salarios.joblib")
 
@app.get("/predict_params")
def predict_params(
    años_de_trabajo: int,
    nivel_de_experiencia: str,
    tipo_de_empleo: str,
    titulo_del_trabajo: str,
    moneda_de_salario: str,
    residencia_empleo: str,
    relacion_remota: int,
    ubicacion_empresa: str,
    tamaño_empresa: str
):
    try:
        # Crear un diccionario con todos los parámetros
        data = {
            "años_de_trabajo": años_de_trabajo,
            "nivel_de_experiencia": nivel_de_experiencia,
            "tipo_de_empleo": tipo_de_empleo,
            "titulo_del_trabajo": titulo_del_trabajo,
            "moneda_de_salario": moneda_de_salario,
            "residencia_empleo": residencia_empleo,
            "relacion_remota": relacion_remota,
            "ubicacion_empresa": ubicacion_empresa,
            "tamaño_empresa": tamaño_empresa
        }
 
        # Convertir a DataFrame
        df = DataFrame([data])
 
        # Predecir usando tu pipeline
        pred = model.predict(df)[0]
 
        return {
            "input_data": data,
            "predicted_salary_class": pred
        }
 
    except Exception as e:
        return {"error": str(e)}

    
