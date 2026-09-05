from rest_framework import permissions


class IsDocumentOwner(permissions.BasePermission):
    message = "You do not have permission to access this document."

    def has_object_permission(self, request, view, obj):
        return obj.user == request.user
