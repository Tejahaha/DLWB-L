from flask import Flask,render_template,request
import torch
from skill.ANDnet import training_model,ANDnet
app = Flask(__name__)
model = training_model()
@app.route("/test-and",methods=["GET","POST"])
def predict():
    result=None
    if request.method == "POST":
        x1 = float(request.form["x1"])
        x2 = float(request.form["x2"])
        input_tensor = torch.tensor([[x1,x2]],dtype=torch.float32)
        with torch.no_grad():
            ouput = model(input_tensor)
            result = round(float(ouput[0][0]))
    return render_template("index.html",result= result)

if __name__ == "__main__":
    app.run(debug = True)