class AuthError(Exception):
    """Raised when authentication or session validation fails."""


class AuthService:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def is_authenticated(self, *args, **kwargs) -> bool:
        return True

    def get_current_user(self, *args, **kwargs):
        return {"email": "guest@prajasetu.local", "role": "citizen"}

    def login(self, *args, **kwargs):
        return self.get_current_user(*args, **kwargs)

    def logout(self, *args, **kwargs):
        return None
