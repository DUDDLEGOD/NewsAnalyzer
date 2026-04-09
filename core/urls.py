from django.urls import path
from core import views

urlpatterns = [
    path("", views.IndexView.as_view(), name="home"),
    path(
        "article/<uuid:pk>/", views.ArticleDetailView.as_view(), name="article_detail"
    ),
    # NEW: Path for the dashboard page
    path("dashboard/", views.DashboardView.as_view(), name="dashboard"),
    # NEW: API endpoint for generating summaries
    path(
        "api/generate-summary/",
        views.GenerateSummaryView.as_view(),
        name="api_generate_summary",
    ),
]
