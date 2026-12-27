from fastapi import FastAPI,HTTPException,status
from fastapi.middleware.cors import CORSMiddleware

from fastapi import Depends
from sqlalchemy.orm import Session

from modal import UserModel,PaymentModel
from schema import UserDB,PaymentDetails



from config import get_db_session,base,engine

base.metadata.create_all(engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_headers=["*"],
    allow_methods=["*"]
)


@app.get("/")
async def root():
    return {
        "Health":"Good"
    }


@app.get("/all_users")
async def get_users(session : Session = Depends(get_db_session)):
    try:
        users = session.query(UserDB).all()

        if not users:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,detail="Users NotFound")

        return {
            "users": users,
            "len": len(users)
        }
    
    except Exception as e:
        return {"error":str(e)}

@app.post("/create_new_user")
async def new_user(user : UserModel, session : Session = Depends(get_db_session)):

    try:
        user = UserDB(
            **user.model_dump()
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        return {"status":"sucessfully created","user":user}

    except Exception as e:
        return {"error":str(e)}

#Terminal Command to run the server
# granian --interface asgi --host 0.0.0.0 --port 8000 --workers 4 --runtime-mode st --loop uvloop --backlog 2048 main:app

if __name__ == '__main__':
    from granian import Granian

    server = Granian(
        "main:app",           
        address="127.0.0.1",
        port=8000,
        workers=4,
        interface="asgi",      
        loop="uvloop",       
        runtime_mode="st",  #(st - Single-threaded Rust runtime per process). If you want multi-threading, you would use "mt")
        backlog=2048
    )
    server.serve()