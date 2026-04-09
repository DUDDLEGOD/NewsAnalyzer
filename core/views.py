import os
import uuid
import logging
from django.views import View
from django.views.generic import FormView, DetailView, TemplateView
from django.shortcuts import redirect, get_object_or_404
from django.contrib import messages
from django.core.files.storage import default_storage
from django.http import JsonResponse
from django.urls import reverse_lazy

from .models import Article
from .forms import AnalysisForm
from .utils import ai_summary
from .services import run_analysis, AnalysisError

logger = logging.getLogger(__name__)


class IndexView(FormView):
    """Handles submission of new analysis requests."""

    template_name = "index.html"
    form_class = AnalysisForm

    # project/NEWS/core/views.py
    def form_valid(self, form):
        input_type = form.cleaned_data.get("input_type")
        content = None

        # --- Handle input by type (Explicitly) ---
        if input_type == "image":
            uploaded = form.cleaned_data.get("image_file")
            if uploaded:
                ext = os.path.splitext(uploaded.name)[1]
                safe_name = f"{uuid.uuid4()}{ext}"
                file_path = default_storage.save(f"uploads/{safe_name}", uploaded)
                content = default_storage.path(file_path)
                logger.info(f"Saved image upload to {file_path}")

        elif input_type == "link":
            content = form.cleaned_data.get("url")
            logger.info(f"Processing URL: {content}")

        elif input_type == "text":
            content = form.cleaned_data.get("text_input")
            logger.info(f"Processing raw text input.")

        # --- End of new logic ---

        if not content:
            messages.error(self.request, "No valid content provided for analysis.")
            return self.form_invalid(form)

        # --- Run synchronous analysis ---
        try:
            messages.info(self.request, "Running analysis... please wait.")
            article = run_analysis(input_type, content)
            if not article:
                raise AnalysisError("Analysis did not return a valid result.")

            messages.success(self.request, "Analysis complete!")
            return redirect("article_detail", pk=article.pk)

        except AnalysisError as err:
            logger.warning(f"Analysis error: {err}")
            messages.error(self.request, str(err))
        except Exception as e:
            logger.exception("Unexpected failure during analysis.")
            messages.error(self.request, "Unexpected error occurred during analysis.")

        # Go back to the homepage on failure
        return redirect("home")


from django.http import JsonResponse
from django.core.serializers.json import DjangoJSONEncoder


class ArticleDetailView(DetailView):
    model = Article
    template_name = "article_detail.html"
    context_object_name = "article"

    def get_json_serializable(self, article):
        # safe serializer that handles related managers and several field types
        def serialize_claim_obj(c):
            # attempt common field names; be defensive
            evidence_list = []
            # try .evidence, .evidence_set or attribute that is iterable
            ev = getattr(c, "evidence", None) or getattr(c, "evidence_set", None)
            if ev is None:
                evidence_list = []
            else:
                if hasattr(ev, "all"):
                    ev_iter = ev.all()
                else:
                    ev_iter = ev
                for e in ev_iter:
                    evidence_list.append(
                        {
                            "title": getattr(e, "title", None),
                            "url": getattr(e, "url", None),
                        }
                    )

            return {
                "text": getattr(c, "text", str(c)),
                "evidence": evidence_list,
            }

        raw_sentiment = getattr(article, "sentiment", None)
        if raw_sentiment is None:
            sentiment = None
        else:
            # coerce whatever it is into a string
            sentiment = str(raw_sentiment)
        # claims
        raw_claims = getattr(article, "claims", None)
        if raw_claims is None:
            claims = []
        elif hasattr(raw_claims, "all"):
            claims = [serialize_claim_obj(c) for c in raw_claims.all()]
        elif isinstance(raw_claims, (list, tuple)):
            claims = raw_claims
        else:
            claims = [str(raw_claims)]

        # entities
        raw_entities = getattr(article, "entities", None)
        if raw_entities is None:
            entities = []
        elif hasattr(raw_entities, "all"):
            entities = [
                {"text": getattr(e, "text", str(e)), "type": getattr(e, "type", None)}
                for e in raw_entities.all()
            ]
        elif isinstance(raw_entities, (list, tuple)):
            entities = [{"text": e} if isinstance(e, str) else e for e in raw_entities]
        else:
            entities = [{"text": str(raw_entities)}]

        return {
            "title": getattr(article, "title", None),
            "body": getattr(article, "body", None),
            "scraped_at": (
                article.scraped_at.isoformat()
                if getattr(article, "scraped_at", None)
                else None
            ),
            "credibility_score": getattr(article, "credibility_score", None),
            "sentiment": sentiment,
            "claims": claims,
            "entities": entities,
            "pk": str(getattr(article, "pk")),
        }

    def render_to_response(self, context, **response_kwargs):
        if self.request.GET.get("format") == "json":
            article = self.get_object()
            data = self.get_json_serializable(article)
            return JsonResponse(data, encoder=DjangoJSONEncoder)
        return super().render_to_response(context, **response_kwargs)


class DashboardView(TemplateView):
    """Dashboard listing all past analyses."""

    template_name = "dashboard.html"

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        context["articles"] = Article.objects.all().order_by("-scraped_at")[
            :50
        ]  # limit for performance
        return context


class GenerateSummaryView(View):
    """Generates AI-based synthesis summaries for a given article."""

    def post(self, request, *args, **kwargs):
        article_id = request.POST.get("article_id")
        if not article_id:
            return JsonResponse({"error": "Article ID not provided."}, status=400)

        article = get_object_or_404(Article, pk=article_id)

        try:
            pipeline_mock = {
                "full_text": article.body,
                "scores": {"confidence": article.credibility_score},
                "sentiment_label": article.sentiment,
                "processed_evidence": [],
                "propaganda_terms": [],
            }

            summary_text = ai_summary.generate_ai_synthesis(pipeline_mock)
            return JsonResponse({"summary": summary_text})

        except Exception as e:
            logger.exception(f"Summary generation failed for article {article_id}")
            return JsonResponse({"error": "Failed to generate summary."}, status=500)
