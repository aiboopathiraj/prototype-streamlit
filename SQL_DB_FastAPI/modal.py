from pydantic import BaseModel
from typing import List,Dict
from uuid import uuid4
from datetime import datetime

class UserModel(BaseModel):
    user_id : str = uuid4()
    user_name : str 
    user_mail : str
    password : str
    subscribed : bool
    created_at : datetime


class PaymentModel(BaseModel):
    payment_id : str
    user_id : str
    amount : int
    plan : str
    expiry_date : datetime
    created_at : datetime