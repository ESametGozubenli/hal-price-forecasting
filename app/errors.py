"""Translated HTTP errors with an internal diagnostic log."""
class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        self.status = status
        self.code = code
        self.message = message
        self.details = details

    def payload(self):
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}
