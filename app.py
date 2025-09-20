from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, computed_field
from typing import Literal, Annotated
import pickle
import pandas as pd

# import the ml model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
    
app = FastAPI()

# pydantic model to validate incoming data
class UserInput(BaseModel):
    age: Annotated[int, Field(..., gt=0 , lt=120, description="Age of the person")]
    gender:Annotated[Literal["Male","Female"], Field(..., description="gender of the person")]
    bmi:Annotated[int, Field(..., gt=0 ,description="bmi of the person")]
    children:Annotated[int, Field(..., gt=0, description= "how many childrens you have")]
    smoker:Annotated[bool, Field(..., description="Is user a smoker")]
    region:Annotated[str, Field(..., description="region where user belongs to")]
    expenses:Annotated[float, Field(...,description="monthly expenses by user")]
    
    @computed_field
    @property
    def lifestyle_risk(self) -> str:
        if self.smoker and self.bmi >30:
            return "high"
        elif self.smoker or self.bmi >27:
            return "medium"
        else:
            return "low"
        
    @computed_field
    @property
    def age_group(self) -> str:
        if self.age < 25:
            return "young"
        elif self.age < 45:
            return "adult"
        elif self.age < 60:
            return "middle_aged"
        return "senior"
    
@app.post('/predict')
def predict_premium(data: UserInput):
        
    input_df = pd.DataFrame([{
        'age':data.age,
        'gender':data.gender,
        'bmi': data.bmi,
        'children': data.children,
        'lifestyle_risk': data.lifestyle_risk,
        'region': data.region,
        'expenses': data.expenses
    }])
    
    prediction = model.predict(input_df)[0]

    return JSONResponse(status_code=200, content = {'predicted_category':prediction})