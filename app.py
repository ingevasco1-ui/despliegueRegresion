import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Título de la aplicación
st.title('Aplicación de Predicción de Rendimiento Académico')
st.write('Ingrese los detalles del estudiante o cargue un archivo para predecir su rendimiento.')

# --- Cargar modelos preentrenados ---
@st.cache_resource
def load_models():
    try:
        one_hot_encoder = joblib.load('one_hot_encoder.joblib')
        minmax_scaler = joblib.load('minmax_scaler.joblib')
        best_knn_model = joblib.load('best_knn_model.joblib')
        return one_hot_encoder, minmax_scaler, best_knn_model
    except FileNotFoundError as e:
        st.error(f"Error al cargar un archivo de modelo: {e}. Asegúrese de que los archivos '.joblib' estén en la misma carpeta.")
        return None, None, None
    except Exception as e:
        st.error(f"Ocurrió un error al cargar los modelos: {e}")
        return None, None, None

one_hot_encoder, minmax_scaler, best_knn_model = load_models()

# Solo proceder si todos los modelos se cargaron correctamente
if one_hot_encoder is not None and minmax_scaler is not None and best_knn_model is not None:

    # --- Selector de modo de entrada ---
    input_mode = st.radio(
        "Seleccione el modo de entrada:",
        ('Ingresar datos manualmente', 'Cargar archivo XLSX')
    )

    model_features_order = [
        'Estilo_activo', 'Estilo_equilibrio', 'Estilo_intuitivo',
        'Estilo_reflexivo', 'Estilo_secuencial', 'Estilo_sensorial',
        'Estilo_verbal', 'Estilo_visual', 'Examen_admision_scaled'
    ]

    if input_mode == 'Ingresar datos manualmente':
        st.header('Entrada manual de datos')
        estilos_aprendizaje_options = one_hot_encoder.categories_[0].tolist() if hasattr(one_hot_encoder, 'categories_') else [
            'activo', 'equilibrio', 'intuitivo', 'reflexivo',
            'secuencial', 'sensorial', 'verbal', 'visual'
        ] # Fallback if encoder not loaded properly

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

        if st.button('Realizar Predicción Manual'):
            input_data = pd.DataFrame({
                'Estilo_Aprendizaje': [estilo_aprendizaje_input],
                'Examen_admisión': [examen_admision_input]
            })
            
            # Apply preprocessing and prediction for single record
            processed_columns = []
            try:
                estilo_aprendizaje_encoded = one_hot_encoder.transform(input_data[['Estilo_Aprendizaje']])
                encoded_df = pd.DataFrame(estilo_aprendizaje_encoded,
                                          columns=one_hot_encoder.get_feature_names_out(['Estilo_Aprendizaje']),
                                          index=input_data.index)
                processed_columns.append(encoded_df)
            except Exception as e:
                st.error(f"Error durante la codificación one-hot: {e}")

            try:
                scaled_examen_admision = minmax_scaler.transform(input_data[['Examen_admisión']])
                scaled_df = pd.DataFrame(scaled_examen_admision,
                                         columns=['Examen_admision_scaled'],
                                         index=input_data.index)
                processed_columns.append(scaled_df)
            except Exception as e:
                st.error(f"Error durante el escalado MinMax: {e}")

            final_input_df = pd.concat(processed_columns, axis=1)

            # Align columns with model's expected order, fill missing with 0.0
            for col in model_features_order:
                if col not in final_input_df.columns:
                    final_input_df[col] = 0.0
            final_input_df = final_input_df[model_features_order]

            try:
                prediction = best_knn_model.predict(final_input_df)
                st.success(f'La predicción del rendimiento es: **{prediction[0]:.2f}**')
            except Exception as e:
                st.error(f"Error al realizar la predicción: {e}")

    elif input_mode == 'Cargar archivo XLSX':
        st.header('Cargar datos desde un archivo XLSX')
        uploaded_file = st.file_uploader("Seleccione un archivo Excel (.xlsx)", type=["xlsx"])

        if uploaded_file is not None:
            try:
                df_uploaded = pd.read_excel(uploaded_file)
                st.write("Datos cargados:")
                st.dataframe(df_uploaded.head())

                # Ensure expected columns are present
                required_cols = ['Estilo_Aprendizaje', 'Examen_admisión']
                if not all(col in df_uploaded.columns for col in required_cols):
                    st.error(f"El archivo debe contener las columnas: {', '.join(required_cols)}")
                else:
                    st.write("Realizando predicciones para los datos cargados...")

                    processed_data_list = []

                    for index, row in df_uploaded.iterrows():
                        single_record_df = pd.DataFrame([row])

                        # Drop 'ID' if present
                        if 'ID' in single_record_df.columns:
                            single_record_df = single_record_df.drop(columns=['ID'])

                        processed_columns = []

                        # 1. One-hot encoding para 'Estilo_Aprendizaje'
                        try:
                            estilo_aprendizaje_encoded = one_hot_encoder.transform(single_record_df[['Estilo_Aprendizaje']])
                            encoded_df = pd.DataFrame(estilo_aprendizaje_encoded,
                                                      columns=one_hot_encoder.get_feature_names_out(['Estilo_Aprendizaje']),
                                                      index=single_record_df.index)
                            processed_columns.append(encoded_df)
                        except Exception as e:
                            st.warning(f"Error durante la codificación one-hot para fila {index}: {e}")
                            continue

                        # 2. MinMax scaling para 'Examen_admisión'
                        try:
                            scaled_examen_admision = minmax_scaler.transform(single_record_df[['Examen_admisión']])
                            scaled_df = pd.DataFrame(scaled_examen_admision,
                                                     columns=['Examen_admision_scaled'],
                                                     index=single_record_df.index)
                            processed_columns.append(scaled_df)
                        except Exception as e:
                            st.warning(f"Error durante el escalado MinMax para fila {index}: {e}")
                            continue

                        if processed_columns:
                            final_record_df = pd.concat(processed_columns, axis=1)

                            # Align columns with model's expected order, fill missing with 0.0
                            for col in model_features_order:
                                if col not in final_record_df.columns:
                                    final_record_df[col] = 0.0
                            final_record_df = final_record_df[model_features_order]
                            processed_data_list.append(final_record_df)
                    
                    if processed_data_list:
                        df_for_prediction = pd.concat(processed_data_list, ignore_index=True)
                        try:
                            predictions = best_knn_model.predict(df_for_prediction)
                            df_uploaded['Predicción_Rendimiento'] = predictions
                            st.success("Predicciones realizadas exitosamente:")
                            st.dataframe(df_uploaded)
                        except Exception as e:
                            st.error(f"Error al realizar las predicciones en el archivo: {e}")
                    else:
                        st.warning("No se pudieron procesar datos válidos para la predicción.")

            except Exception as e:
                st.error(f"Error al leer el archivo Excel: {e}")

else:
    st.warning("No se pudieron cargar todos los modelos. Asegúrese de que los archivos .joblib existan en la misma carpeta que la aplicación Streamlit.")
