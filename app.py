import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Título de la aplicación
st.title('Aplicación de Predicción de Rendimiento Académico')
st.write('Ingrese los detalles del estudiante para predecir su rendimiento.')

# --- Cargar modelos preentrenados ---
@st.cache_resource
def load_models():
    try:
        one_hot_encoder = joblib.load('one_hot_encoder.joblib')
        minmax_scaler = joblib.load('minmax_scaler.joblib')
        best_knn_model = joblib.load('best_knn_model.joblib')
        return one_hot_encoder, minmax_scaler, best_knn_model
    except FileNotFoundError as e:
        st.error(f"Error al cargar un archivo de modelo. Asegúrese de que '{{e.filename}}' esté en la misma carpeta.")
        return None, None, None
    except Exception as e:
        st.error(f"Ocurrió un error al cargar los modelos: {e}")
        return None, None, None

one_hot_encoder, minmax_scaler, best_knn_model = load_models()

# Solo proceder si todos los modelos se cargaron correctamente
if one_hot_encoder is not None and minmax_scaler is not None and best_knn_model is not None:

    # --- Entradas del usuario ---
    # Las categorías para Estilo_Aprendizaje deben coincidir con las que el encoder fue entrenado
    # Estas fueron deducidas de los nombres de las columnas en el notebook.
    estilos_aprendizaje_options = [
        'activo', 'equilibrio', 'intuitivo', 'reflexivo',
        'secuencial', 'sensorial', 'verbal', 'visual'
    ]
    estilo_aprendizaje_input = st.selectbox(
        'Estilo de Aprendizaje:',
        options=estilos_aprendizaje_options
    )

    examen_admision_input = st.number_input(
        'Puntuación del Examen de Admisión (0.0 - 5.0):',
        min_value=0.0,
        max_value=5.0,
        value=3.5,
        step=0.1
    )

    # --- Botón de Predicción ---
    if st.button('Realizar Predicción'):
        # Crear un DataFrame con la entrada del usuario
        input_data = pd.DataFrame({
            'Estilo_Aprendizaje': [estilo_aprendizaje_input],
            'Examen_admisión': [examen_admision_input]
        })

        # --- Preprocesamiento de los datos de entrada ---
        processed_columns = []

        # 1. One-hot encoding para 'Estilo_Aprendizaje'
        try:
            estilo_aprendizaje_encoded = one_hot_encoder.transform(input_data[['Estilo_Aprendizaje']])
            one_hot_col_names = [
                'Estilo_activo', 'Estilo_equilibrio', 'Estilo_intuitivo',
                'Estilo_reflexivo', 'Estilo_secuencial', 'Estilo_sensorial',
                'Estilo_verbal', 'Estilo_visual'
            ]
            encoded_df = pd.DataFrame(estilo_aprendizaje_encoded,
                                      columns=one_hot_col_names,
                                      index=input_data.index)
            processed_columns.append(encoded_df)
        except Exception as e:
            st.error(f"Error durante la codificación one-hot: {e}")

        # 2. MinMax scaling para 'Examen_admisión'
        try:
            scaled_examen_admision = minmax_scaler.transform(input_data[['Examen_admisión']])
            scaled_df = pd.DataFrame(scaled_examen_admision,
                                     columns=['Examen_admision_scaled'],
                                     index=input_data.index)
            processed_columns.append(scaled_df)
        except Exception as e:
            st.error(f"Error durante el escalado MinMax: {e}")

        # Combinar todas las columnas procesadas en un DataFrame final
        final_input_df = pd.concat(processed_columns, axis=1)

        # Asegurarse de que el orden de las columnas coincida con el del entrenamiento del modelo
        # (Esto es crucial para la predicción)
        # Las columnas del df_transformed en el notebook eran:
        # ['Estilo_activo', 'Estilo_equilibrio', 'Estilo_intuitivo', 'Estilo_reflexivo',
        #  'Estilo_secuencial', 'Estilo_sensorial', 'Estilo_verbal', 'Estilo_visual',
        #  'Examen_admision_scaled']
        model_features_order = [
            'Estilo_activo', 'Estilo_equilibrio', 'Estilo_intuitivo',
            'Estilo_reflexivo', 'Estilo_secuencial', 'Estilo_sensorial',
            'Estilo_verbal', 'Estilo_visual', 'Examen_admision_scaled'
        ]

        # Asegurar que todas las columnas esperadas por el modelo existan en final_input_df
        # y en el orden correcto. Si alguna columna no existe (por ejemplo, si el one-hot encoder
        # no produce una categoría), se rellenará con 0.0.
        for col in model_features_order:
            if col not in final_input_df.columns:
                final_input_df[col] = 0.0
        
        final_input_df = final_input_df[model_features_order]

        # --- Realizar la Predicción ---
        try:
            prediction = best_knn_model.predict(final_input_df)
            st.success(f'La predicción del rendimiento es: **{prediction[0]:.2f}**')
        except Exception as e:
            st.error(f"Error al realizar la predicción: {e}")

else:
    st.warning("No se pudieron cargar todos los modelos. Asegúrese de que los archivos .joblib existan.")
