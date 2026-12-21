from pydantic_settings import BaseSettings
from dotenv import load_dotenv


load_dotenv()

class Settings(BaseSettings):
    CHAT_ENDPOINT_URL: str = "http://localhost:8000/chat/answer"
    UPLOAD_ENDPOINT_URL: str = "http://localhost:8000/documents/upload"
    STATUS_ENDPOINT_URL: str = "http://localhost:8000/documents/status"

    class Config:
        env_file = ".env"
        extra="allow"