"""Login and JWT checks."""

from datetime import UTC, datetime, timedelta
from functools import cache
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from pydantic_settings import BaseSettings, SettingsConfigDict

ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(hours=1)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    admin_username: str
    admin_password: str
    jwt_secret: str


@cache
def get_auth_settings() -> AuthSettings:
    return AuthSettings()


def check_password(username: str, password: str, settings: AuthSettings) -> bool:
    same_name = compare_digest(username.encode(), settings.admin_username.encode())
    same_password = compare_digest(password.encode(), settings.admin_password.encode())
    return same_name and same_password


def create_token(username: str, settings: AuthSettings) -> str:
    payload = {"sub": username, "exp": datetime.now(UTC) + TOKEN_LIFETIME}
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    settings: Annotated[AuthSettings, Depends(get_auth_settings)],
) -> str:
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM])
    except jwt.InvalidTokenError as error:
        raise HTTPException(
            status_code=401,
            detail="Неверный или просроченный токен",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error
    return str(payload["sub"])
