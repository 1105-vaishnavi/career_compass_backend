from django.urls import path
from .views import AnalyzeView, ChatView

urlpatterns = [
    path('analyze/', AnalyzeView.as_view(), name='analyze'),
    path('chat/', ChatView.as_view(), name='chat'),
]
