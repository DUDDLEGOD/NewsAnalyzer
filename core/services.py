import logging
from django.db import transaction
from .models import Article, ArticleAnalysis, Claim
from .utils import pipeline

# We don't need 'save_analysis_results' here anymore, pipeline handles it
# from .utils.storage import save_analysis_results

logger = logging.getLogger(__name__)


class AnalysisError(Exception):
    """Custom exception for analysis failures."""

    pass


def run_analysis(input_type: str, content: str) -> Article:
    """
    High-level service to run the full pipeline and save results.
    """
    try:
        # 1. Create an INSTANCE of the pipeline first
        analysis_instance = pipeline.AnalysisPipeline(input_type, content)

        # 2. Now, call the run() method on that instance
        # This method returns the fully saved Article object or None
        article_object = analysis_instance.run()

        # 3. Check if the pipeline was successful
        if not article_object:
            raise AnalysisError(
                "Analysis pipeline failed to produce a valid article object."
            )

        # The pipeline already saved the article. We just need to return it.
        logger.info(
            f"Successfully created Article {article_object.id} with score {article_object.credibility_score}"
        )
        return article_object

    except Exception as e:
        logger.exception(f"Analysis service failed with error: {e}")
        raise AnalysisError(f"An unexpected error occurred during analysis: {e}")
