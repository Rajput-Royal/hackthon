"""
Review Service: Generates structured peer review using Groq API.
Groq uses an OpenAI-compatible API with ultra-fast LLaMA inference.
Model: llama-3.3-70b-versatile (best free tier model for long-context tasks)
"""

import json
import re
import logging
from typing import Dict, List, Optional, Any

from groq import Groq

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

REVIEW_SYSTEM_PROMPT = """You are an expert academic peer reviewer with deep knowledge across computer science, engineering, medicine, social sciences, and natural sciences. You have reviewed papers for top-tier venues like NeurIPS, ICML, Nature, Science, CVPR, ACL, and IEEE transactions.

Your reviews are:
- Thorough and detailed, citing specific parts of the paper
- Constructive and actionable (not just identifying problems, but suggesting fixes)
- Balanced (acknowledging strengths alongside weaknesses)
- Calibrated to publication standards of top venues

CRITICAL: You must return ONLY a valid JSON object with no markdown formatting, no backticks, no commentary before or after. Pure JSON only."""


REVIEW_PROMPT_TEMPLATE = """Review the following research paper and provide a comprehensive structured review.

PAPER TITLE: {title}

PAPER CONTENT:
{content}

PAPER STATISTICS:
- Word count: ~{word_count}
- Estimated pages: ~{pages}
- References found: ~{ref_count}
- Figures found: ~{figure_count}
- Tables found: ~{table_count}

TASK:
1. Carefully read all sections of the paper provided
2. Assess novelty by considering what related work likely exists in this field
3. Evaluate methodology, results, writing quality, and technical soundness
4. Identify missing citations, logical gaps, and areas for improvement
5. Synthesize everything into a comprehensive structured review

Return EXACTLY this JSON structure (all fields required, no extra text):
{{
  "overall_score": <integer 1-10>,
  "review_summary": "<3-5 sentence overview assessing the paper's merit, contribution, and quality>",
  "recommendation": "<exactly one of: Accept | Minor Revision | Major Revision | Reject>",
  "recommendation_rationale": "<2-3 sentences explaining the recommendation with specific reasoning>",
  "novelty_assessment": "<detailed assessment of the paper's novelty, originality and contribution to the field>",
  "sections": {{
    "abstract": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": ["<specific strength with reference to content>"],
      "weaknesses": ["<specific weakness with reference to content>"],
      "suggestions": ["<specific actionable suggestion>"]
    }},
    "introduction": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }},
    "related_work": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }},
    "methodology": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }},
    "results": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }},
    "conclusion": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }},
    "references": {{
      "score": <1-10>,
      "present": <true/false>,
      "strengths": [],
      "weaknesses": [],
      "suggestions": []
    }}
  }},
  "critical_issues": ["<issue that may cause outright rejection if not addressed>"],
  "major_revisions": ["<significant change needed before acceptance>"],
  "minor_revisions": ["<small improvement that would strengthen the paper>"],
  "writing_quality": {{
    "score": <1-10>,
    "clarity": "<assessment of clarity and readability>",
    "grammar_language": "<assessment of grammar and language quality>",
    "structure_flow": "<assessment of paper structure and logical flow>"
  }},
  "technical_soundness": {{
    "score": <1-10>,
    "methodology_validity": "<assessment of methodological rigor>",
    "statistical_analysis": "<assessment of statistical methods and analysis>",
    "reproducibility": "<assessment of whether experiments can be reproduced>"
  }},
  "related_literature_gaps": ["<specific paper/topic that should be cited but is missing>"],
  "web_search_findings": ["<based on your knowledge, relevant recent work in this area>"],
  "checklist": {{
    "clear_problem_statement": <true/false>,
    "adequate_related_work": <true/false>,
    "sound_methodology": <true/false>,
    "sufficient_experiments": <true/false>,
    "proper_statistical_analysis": <true/false>,
    "reproducibility_ensured": <true/false>,
    "proper_citations": <true/false>,
    "clear_contributions": <true/false>,
    "limitations_discussed": <true/false>,
    "future_work_mentioned": <true/false>
  }},
  "ethical_concerns": "<any ethical issues: bias, privacy, safety, dual-use concerns, or 'None identified'>",
  "strengths_summary": ["<top 3-5 overall strengths of the paper>"],
  "weaknesses_summary": ["<top 3-5 overall weaknesses of the paper>"]
}}"""


class ReviewService:
    """Generates structured academic peer reviews using Groq's fast LLaMA inference."""

    def __init__(self, api_key: str, model: str = DEFAULT_GROQ_MODEL):
        self.client = Groq(api_key=api_key)
        self.model = model

    def _build_review_prompt(
        self,
        sections: Dict[str, str],
        metadata: Dict,
        relevant_chunks: List[Dict],
    ) -> str:
        """Assemble the review prompt with paper content."""

        content_parts = []
        section_order = [
            "abstract",
            "introduction",
            "related_work",
            "methodology",
            "results",
            "discussion",
            "conclusion",
            "references",
        ]

        total_chars = 0
        MAX_CONTENT_CHARS = 12000  # conservative for Groq token limits

        for section in section_order:
            text = sections.get(section, "").strip()
            if not text:
                continue
            header = f"\n=== {section.upper().replace('_', ' ')} ===\n"
            section_text = header + text[:2000]
            if total_chars + len(section_text) > MAX_CONTENT_CHARS:
                remaining = MAX_CONTENT_CHARS - total_chars
                if remaining > 200:
                    content_parts.append(section_text[:remaining] + "\n[... truncated ...]")
                break
            content_parts.append(section_text)
            total_chars += len(section_text)

        if not content_parts:
            full_text = sections.get("full_text", "")
            content_parts.append(full_text[:MAX_CONTENT_CHARS])

        paper_content = "\n".join(content_parts)

        return REVIEW_PROMPT_TEMPLATE.format(
            title=metadata.get("title", "Unknown Title"),
            content=paper_content,
            word_count=metadata.get("word_count", 0),
            pages=metadata.get("estimated_pages", 0),
            ref_count=metadata.get("reference_count", 0),
            figure_count=metadata.get("figure_count", 0),
            table_count=metadata.get("table_count", 0),
        )

    def _call_groq(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> str:
        """
        Call Groq API. Tries primary model first, falls back to
        llama-3.1-8b-instant if the 70b model hits rate limits.
        """
        fallback_model = "llama-3.1-8b-instant"

        for attempt, model in enumerate([self.model, fallback_model]):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = response.choices[0].message.content or ""
                if content.strip():
                    if attempt > 0:
                        logger.info(f"Used fallback model: {model}")
                    else:
                        logger.info(f"Review generated with {model}")
                    return content
            except Exception as e:
                err = str(e)
                if attempt == 0 and ("rate_limit" in err.lower() or "429" in err):
                    logger.warning(f"Rate limit on {model}, trying fallback {fallback_model}...")
                    continue
                raise

        return ""

    def _parse_review_json(self, raw_text: str) -> Dict:
        """
        Robustly parse JSON from Groq's response.
        Handles: extra text before/after JSON, markdown fences, trailing commas.
        """
        if not raw_text:
            raise ValueError("Empty response from Groq")

        # Strategy 1: Direct parse
        try:
            return json.loads(raw_text.strip())
        except json.JSONDecodeError:
            pass

        # Strategy 2: Strip markdown fences
        cleaned = re.sub(r"```(?:json)?\s*", "", raw_text, flags=re.IGNORECASE)
        cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Strategy 3: Extract outermost { ... }
        brace_start = raw_text.find("{")
        brace_end = raw_text.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            try:
                return json.loads(raw_text[brace_start: brace_end + 1])
            except json.JSONDecodeError:
                pass

        # Strategy 4: Fix trailing commas then retry
        fixed = re.sub(r",\s*([}\]])", r"\1", raw_text)
        brace_start = fixed.find("{")
        brace_end = fixed.rfind("}")
        if brace_start != -1 and brace_end != -1:
            try:
                return json.loads(fixed[brace_start: brace_end + 1])
            except json.JSONDecodeError:
                pass

        raise ValueError(
            f"Could not parse JSON from Groq response. First 500 chars: {raw_text[:500]}"
        )

    def _build_fallback_review(self, error_msg: str) -> Dict:
        """Return a structured error review when generation fails."""
        return {
            "overall_score": 0,
            "review_summary": f"Review generation failed: {error_msg}",
            "recommendation": "N/A",
            "recommendation_rationale": "Review could not be generated due to a system error.",
            "novelty_assessment": "Unable to assess.",
            "sections": {
                s: {
                    "score": 0,
                    "present": False,
                    "strengths": [],
                    "weaknesses": [],
                    "suggestions": [],
                }
                for s in [
                    "abstract", "introduction", "related_work",
                    "methodology", "results", "conclusion", "references",
                ]
            },
            "critical_issues": [f"System error: {error_msg}"],
            "major_revisions": [],
            "minor_revisions": [],
            "writing_quality": {
                "score": 0, "clarity": "N/A",
                "grammar_language": "N/A", "structure_flow": "N/A",
            },
            "technical_soundness": {
                "score": 0, "methodology_validity": "N/A",
                "statistical_analysis": "N/A", "reproducibility": "N/A",
            },
            "related_literature_gaps": [],
            "web_search_findings": [],
            "checklist": {},
            "ethical_concerns": "N/A",
            "strengths_summary": [],
            "weaknesses_summary": [],
            "error": True,
            "error_message": error_msg,
        }

    def generate_review(
        self,
        sections: Dict[str, str],
        metadata: Dict,
        relevant_chunks: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Main entry point: generate a comprehensive paper review via Groq.

        Args:
            sections: dict of section_name -> text
            metadata: dict with title, word_count, etc.
            relevant_chunks: optional list of retrieved RAG chunks

        Returns:
            Structured review dict
        """
        if relevant_chunks is None:
            relevant_chunks = []

        try:
            prompt = self._build_review_prompt(sections, metadata, relevant_chunks)
            messages = [
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ]

            raw_response = self._call_groq(messages, max_tokens=4096)

            if not raw_response.strip():
                return self._build_fallback_review("Empty response from Groq")

            review = self._parse_review_json(raw_response)
            review["_generated_with_web_search"] = False  # Groq is knowledge-based
            return review

        except Exception as e:
            error_str = str(e)
            if "401" in error_str or "invalid_api_key" in error_str.lower():
                return self._build_fallback_review(
                    "Invalid API key. Please check your GROQ_API_KEY in .env"
                )
            elif "429" in error_str or "rate_limit" in error_str.lower():
                return self._build_fallback_review(
                    "Rate limit exceeded. Please wait a moment and try again."
                )
            else:
                logger.exception("Unexpected error in generate_review")
                return self._build_fallback_review(error_str)
