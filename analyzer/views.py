from django.shortcuts import render

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- simple skills list (you can expand later) ----
SKILLS = [
    "python", "java", "django", "react", "sql",
    "docker", "aws", "html", "css", "javascript",
    "communication", "teamwork", "problem solving"
]

def preprocess(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def extract_skills(text: str):
    text_low = text.lower()
    found = set()
    for skill in SKILLS:
        if skill in text_low:
            found.add(skill)
    return found

def compute_similarity_score(jd_text: str, resume_text: str) -> float:
    docs = [jd_text, resume_text]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(docs)
    sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(sim * 10, 1)  # 0–1 -> 0–10

def analyze_job_resume(job_description: str, resume_text: str):
    jd_clean = preprocess(job_description)
    resume_clean = preprocess(resume_text)

    score = compute_similarity_score(jd_clean, resume_clean)

    jd_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume_text)

    missing = list(jd_skills - resume_skills)
    matched = list(jd_skills & resume_skills)

    if missing:
        main_missing = missing[0]
        tip = (
            f"This role requires '{main_missing}', which is not visible in your resume. "
            "If you have related experience, add a bullet like "
            f"'Used {main_missing} (or related tools) to complete assignments or projects.'"
        )
    else:
        tip = (
            "Your skills strongly match this role. Emphasize your most relevant project "
            "and mention concrete impact (numbers, results)."
        )

    return {
        "score": score,
        "matched_skills": matched,
        "missing_skills": missing[:5],
        "tip": tip,
    }

class AnalyzeView(APIView):
    def post(self, request):
        job_description = request.data.get("job_description", "")
        resume_text = request.data.get("resume_text", "")

        if not job_description or not resume_text:
            return Response(
                {"detail": "job_description and resume_text are required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        result = analyze_job_resume(job_description, resume_text)
        return Response(result, status=status.HTTP_200_OK)


class ChatView(APIView):
    def post(self, request):
        question = request.data.get("question", "").lower()

        if "data science" in question:
            answer = "Learn Python, Pandas, NumPy, SQL, statistics, and basic machine learning."
        elif "frontend" in question:
            answer = "Learn HTML, CSS, JavaScript, React, APIs, and Git."
        elif "backend" in question:
            answer = "Learn Python, Django, REST APIs, databases (SQL), and deployment basics."
        else:
            answer = "Focus on core skills for your target role, build 2–3 projects, and highlight them in your resume."

        return Response({"answer": answer}, status=status.HTTP_200_OK)

