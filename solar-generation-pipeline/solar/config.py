"""인증키를 코드가 아니라 환경변수(.env)에서 읽는다."""
import os

from dotenv import load_dotenv

load_dotenv()


def get_key(name):
    key = os.getenv(name)
    if not key:
        raise RuntimeError(f"{name}가 없습니다. .env.example을 .env로 복사해 값을 채우세요.")
    return key
