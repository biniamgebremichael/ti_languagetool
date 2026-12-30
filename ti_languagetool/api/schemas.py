"""Pydantic schemas matching LanguageTool /v2/ JSON responses and /v1/ auth contracts."""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


class SoftwareInfo(BaseModel):
    name: str = "Tigrinya LanguageTool"
    version: str
    apiVersion: int = 1
    premium: bool = False
    status: str = "OK"


class DetectedLanguage(BaseModel):
    name: str = "Tigrinya"
    code: str = "ti"
    confidence: float = 1.0


class LanguageInfo(BaseModel):
    name: str = "Tigrinya"
    code: str = "ti"
    detectedLanguage: DetectedLanguage = Field(default_factory=DetectedLanguage)


class Replacement(BaseModel):
    value: str


class ContextSnippet(BaseModel):
    text: str
    offset: int
    length: int


class CategoryInfo(BaseModel):
    id: str
    name: str


class RuleInfo(BaseModel):
    id: str
    subId: Optional[str] = None
    description: str
    issueType: str
    category: CategoryInfo


class MatchItem(BaseModel):
    message: str
    shortMessage: str
    replacements: List[Replacement]
    offset: int
    length: int
    context: ContextSnippet
    sentence: str
    type: dict = Field(default_factory=lambda: {"typeName": "Other"})
    rule: RuleInfo
    ignoreForIncompleteSentence: bool = False
    contextForValidation: int = 1


class CheckResponse(BaseModel):
    software: SoftwareInfo
    warnings: dict = Field(default_factory=lambda: {"incompleteResults": False})
    language: LanguageInfo
    matches: List[MatchItem]
    contextAware: Optional[bool] = None


class HtmlCheckResponse(CheckResponse):
    plainText: str
    annotatedHtml: Optional[str] = None
    words: Dict[str, List[str]] = Field(default_factory=dict)


class WordsResponse(BaseModel):
    words: List[str]


class WordAddResponse(BaseModel):
    added: bool


class WordDeleteResponse(BaseModel):
    deleted: bool


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=191)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    email: Optional[str] = None
    username: Optional[str] = None
    api_key: str
    is_guest: bool = False
    email_verified: bool = True


class RegisterResponse(BaseModel):
    message: str
    email: str
    verification_required: bool = True
    email_sent: bool = False


class VerifyEmailRequest(BaseModel):
    token: str = Field(min_length=8, max_length=256)


class ResendVerificationRequest(BaseModel):
    email: str = Field(min_length=3, max_length=191)


class UserMeResponse(BaseModel):
    id: Union[int, str]
    email: Optional[str] = None
    username: str
    api_key: str
    is_guest: bool = False
    email_verified: bool = False


class GroupCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)


class GroupMemberRequest(BaseModel):
    email: str
