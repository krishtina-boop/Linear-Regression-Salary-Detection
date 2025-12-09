from flask import Flask, request, render_template, jsonify
import pandas as pd
import pickle

app = Flask(__name__)

model = pickle.load(open("salary_model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))


def salary_prediction(age, gender, education_level, job_title, years_of_experience):
    # Create input DataFrame
    input_data = pd.DataFrame({
        'Age': [age],
        'Years of Experience': [years_of_experience],
        'Gender_' + gender: [1],
        'Education Level_' + education_level: [1],      
        'Job Title_' + job_title: [1]
    })

    # Add missing columns
    for col in model_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Reorder columns
    input_data = input_data[model_columns]

    # Predict
    predicted_salary = model.predict(input_data)[0]
    return predicted_salary


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Receive JSON from fetch() in JavaScript
    data = request.get_json()

    age = int(data['age'])
    gender = data['gender']
    education_level = data['education_level']
    job_title = data['job_title']
    years_of_experience = float(data['years_of_experience'])

    # Predict salary
    salary = salary_prediction(age, gender, education_level, job_title, years_of_experience)

    return jsonify({'predicted_salary': round(salary, 2)})


if __name__ == '__main__':
    app.run(debug=True)
