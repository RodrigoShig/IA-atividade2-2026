import pandas as pd
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

model = joblib.load('models/modelo_evasao.joblib')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':

        form_data = {
            'idade': [int(request.form['idade'])],
            'genero': [request.form['genero']],
            'estado_civil': [request.form['estado_civil']],
            'tipo_escola_ensino_medio': [request.form['tipo_escola_ensino_medio']],
            'nota_enem': [int(request.form['nota_enem'])],
            'renda_familiar': [float(request.form['renda_familiar'])],
            'bolsa_estudos': [request.form['bolsa_estudos']],
            'mora_com_familia': [request.form['mora_com_familia']],
            'trabalha': [request.form['trabalha']],
            'horas_estudo_semanal': [int(request.form['horas_estudo_semanal'])],
            'tem_computador': [request.form['tem_computador']],
            'distancia_campus_km': [float(request.form['distancia_campus_km'])],
            'recebe_assistencia_estudantil': [request.form['recebe_assistencia_estudantil']],
            'primeira_opcao_curso': [request.form['primeira_opcao_curso']]
        }

        df_input = pd.DataFrame(form_data)
        
        resultado = model.predict(df_input)[0]

        return render_template('resultado.html', predicao=resultado)

if __name__ == '__main__':
    app.run(debug=True)