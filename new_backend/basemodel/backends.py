from django.contrib.auth.backends import ModelBackend
from django.conf import settings


class PepperModelBackend(ModelBackend):
    """Append PASSWORD_PEPPER before password validation."""

    def authenticate(self, request, username=None, password=None, **kwargs):
        if username is None or password is None:
            return None

        try:
            user = self.user_class.objects.get(username=username)
        except self.user_class.DoesNotExist:
            self.user_class().set_password(password)
            return None

        peppered_password = password + settings.PASSWORD_PEPPER
        if user.check_password(peppered_password):
            return user
        return None

    @property
    def user_class(self):
        from django.contrib.auth import get_user_model
        return get_user_model()
