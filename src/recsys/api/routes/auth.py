"""Token issuing."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm

from recsys.api.auth import (
    AuthSettings,
    check_password,
    create_token,
    get_auth_settings,
)
from recsys.api.schemas import ErrorResponse, TokenResponse

router = APIRouter(tags=["auth"])


@router.post(
    "/auth/token",
    responses={
        401: {"model": ErrorResponse, "description": "Неверный логин или пароль"}
    },
)
def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    settings: Annotated[AuthSettings, Depends(get_auth_settings)],
) -> TokenResponse:
    """Выдаёт токен по логину и паролю."""
    if not check_password(form.username, form.password, settings):
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")
    token = create_token(form.username, settings)
    return TokenResponse(access_token=token, token_type="bearer")
