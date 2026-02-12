import pickle
import numpy as np 
import pandas as pd 
from sklearn.preprocessing import StandardScaler
from flask import Flask,render_template,request,jsonify 
## import pickle models
logisticModel = pickle.load(open("Models/logistic.pkl","rb"))
standard_scaler = pickle.load(open("Models/scaler.pkl","rb"))
if not hasattr(logisticModel, 'multi_class'):
    logisticModel.multi_class = 'ovr'
application = Flask(__name__)
app = application
@app.route("/")
def index():
    return render_template("/index.html")
@app.route("/prediction",methods=['POST','GET'])
def prediction():
    if(request.method == 'POST'):
        outlook = request.form.get('Outlook')
        temperature = request.form.get('Temperature')
        humidity = request.form.get('Humidity')
        windy = request.form.get('Windy')
        ## Manually Encoding 
        ## One-Hot-Encoding
        outlook_overcast = 1 if outlook == 'Overcast' else 0
        outlook_rainy = 1 if outlook == 'Rainy' else 0
        outlook_sunny = 1 if outlook == 'Sunny' else 0
        ## Ordinal-Encoding
        temperature_map = {'Cool':0,'Mild':1,'Hot':2}
        humidity_map = {'Normal':0,'High':1}
        temperature_val = temperature_map.get(temperature,0)
        humidity_val = humidity_map.get(humidity,0)
        ## Binary Encoding
        windy_val = 1 if windy == 'True' else 0
        features = np.array([[temperature_val,humidity_val,windy_val,outlook_overcast,outlook_rainy,outlook_sunny]])
        scaledValues = standard_scaler.transform(features)
        probabilities = logisticModel.predict_proba(scaledValues)
        # predictedValue = logisticModel.predict(scaledValues)
        prob_yes = probabilities[0][1]
    
        print(f"Probability of 'Yes': {prob_yes:.2f}")

        result = "Time to Play! 🎾" if prob_yes >= 0.66 else "Better stay inside. 🏠"

        return render_template('prediction.html', prediction_text=result)
    
    return render_template("/prediction.html")





if __name__=="__main__":
    app.run(debug=True)
