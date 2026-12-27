from sqlalchemy import Column,Integer,String,ForeignKey,Boolean
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.sql import func
from config import base


class UserDB(base):
    __tablename__ = "User"

    user_id = Column(String(255), unique=True, primary_key=True)
    user_name = Column(String(255))
    user_mail = Column(String(255))
    password = Column(String(255))
    subscribed = Column(Boolean)
    created_at = Column(String(255),server_default=func.now())


class PaymentDetails(base):
    __tablename__ = "Payment"

    payment_id = Column(String(255),primary_key=True)
    user_id = Column(ForeignKey("User.user_id"))
    amount = Column(Integer)
    plan = Column(String(255))
    expiry_date = Column(String(255))
    created_at = Column(String(255),server_default=func.now())
