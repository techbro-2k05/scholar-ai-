from rest_framework.throttling import AnonRateThrottle, UserRateThrottle


class LoginRateThrottle(AnonRateThrottle):
    scope = 'login'


class UploadRateThrottle(UserRateThrottle):
    scope = 'upload'


class AnalysisRateThrottle(UserRateThrottle):
    scope = 'analysis'


class GriceWeightsThrottle(UserRateThrottle):
    scope = 'grice'
