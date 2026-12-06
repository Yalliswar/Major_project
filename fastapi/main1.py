
import os
import json
from datetime import datetime, timezone
from io import BytesIO

import fitz
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from openai import OpenAI
from pymongo import MongoClient
from bson import ObjectId
from pydantic import BaseModel
import re

# --------------------------------
# MCQ ANSWER MODEL
# --------------------------------

class MCQAnswers(BaseModel):
    resume_id: str
    test_id: str
    answers: dict[int, str]
# --------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MONGO_URI = os.getenv("MONGO_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "career_guidance")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing in .env")

if not MONGO_URI:
    raise RuntimeError("MONGO_URI is missing in .env")


# --------------------------------
# 2. INITIALIZE APPLICATIONS
# --------------------------------

app = FastAPI(
    title="AI Student Career Guidance API",
    description="AI-powered resume analysis and career recommendations",
    version="1.0"
)

ai_client = OpenAI(api_key=OPENAI_API_KEY)

mongo_client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000
)

db = mongo_client[DATABASE_NAME]
resume_collection = db["resume_analysis"]
mock_test_collection = db["mock_tests"]


# --------------------------------
# 3. HEALTH CHECK
# --------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to AI Career Guidance System",
        "status": "Running"
    }


@app.get("/health")
def health():
    try:
        mongo_client.admin.command("ping")
        return {
            "api": "Working",
            "database": "Connected"
        }
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed"
        )


# --------------------------------
# 4. EXTRACT TEXT FROM PDF
# --------------------------------

def extract_pdf_text(file_bytes):

    pdf = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    text = ""

    for page in pdf:
        text += page.get_text()

    pdf.close()

    return text


# --------------------------------
# 5. EXTRACT TEXT FROM DOCX
# --------------------------------

def extract_docx_text(file_bytes):

    document = Document(
        BytesIO(file_bytes)
    )

    text = ""

    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"

    for table in document.tables:
        for row in table.rows:
            text += " ".join(
                cell.text for cell in row.cells
            ) + "\n"

    return text


# --------------------------------
# 6. AI RESUME ANALYSIS
# --------------------------------

def analyze_resume(resume_text):

    prompt = f"""
You are an expert student career guidance assistant.

Analyze this resume:

{resume_text[:25000]}

Return a JSON object with these fields:

{{
    "candidate_summary": "Candidate summary",
    "education": ["Education details"],
    "skills_found": ["Skills"],
    "recommended_careers": [
        {{
            "role": "Job role",
            "reason": "Reason",
            "required_skills": ["Skills"]
        }}
    ],
    "missing_skills": ["Missing skills"],
    "learning_roadmap": [
        {{
            "month": "Month 1",
            "topic": "Topic",
            "tasks": ["Task 1", "Task 2"]
        }}
    ],
    "projects_to_build": ["Project ideas"],
    "resume_improvements": ["Suggestions"],
    "interview_preparation": ["Topics"]
}}

Do not invent qualifications or experience.
Return valid JSON only.
"""

    try:

        response = ai_client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            text={
                "format": {
                    "type": "json_object"
                }
            }
        )

        result = response.output_text

        print("AI RESPONSE:", result[:2000])

        if not result:
            raise ValueError("AI returned an empty response")

        analysis = json.loads(result)

        return analysis

    except json.JSONDecodeError as e:

        print("JSON ERROR:", e)
        print("INVALID AI RESPONSE:", result[:2000])

        raise HTTPException(
            status_code=502,
            detail="AI returned invalid JSON"
        )

    except HTTPException:
        raise

    except Exception as e:

        print("AI API ERROR:", repr(e))

        raise HTTPException(
            status_code=502,
            detail="AI analysis failed. Check terminal for details."
        )


# --------------------------------
# 7. UPLOAD AND ANALYZE RESUME
# --------------------------------

@app.post("/analyze-resume")
async def upload_resume(
    file: UploadFile = File(...)
):

    allowed_extensions = [".pdf", ".docx"]

    filename = (file.filename or "").lower()

    extension = os.path.splitext(filename)[1]

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported"
        )

    file_bytes = await file.read()

    if len(file_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must be below 5 MB"
        )

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    try:

        # Extract resume text

        if extension == ".pdf":
            resume_text = extract_pdf_text(file_bytes)

        else:
            resume_text = extract_docx_text(file_bytes)

        if not resume_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in resume"
            )

        # Generate AI analysis

        analysis = analyze_resume(resume_text)

        # Store analysis in MongoDB
        # Original resume is not stored.

        document = {
            "filename": os.path.basename(filename),
            "analysis": analysis,
            "created_at": datetime.now(timezone.utc)
        }

        inserted = resume_collection.insert_one(document)

        return {
            "message": "Resume analyzed successfully",
            "resume_id": str(inserted.inserted_id),
            "analysis": analysis
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Resume analysis failed: {str(e)}"
        )

    finally:
        await file.close()





# --------------------------------
# AI RESUME ANALYSIS + ATS SCORE
# --------------------------------

def analyze_resume(resume_text):

    prompt = f"""
You are an expert ATS resume evaluator
and student career guidance assistant.

Analyze the following resume:

{resume_text[:25000]}

Evaluate the resume using general ATS standards.
Do not require a job description.

ATS SCORING RULES:
- Resume structure and readability: 20 points
- Skills and relevant keywords: 25 points
- Education and qualifications: 15 points
- Projects and practical experience: 20 points
- Achievements and measurable impact: 10 points
- Grammar and professional presentation: 10 points

The total ATS score must be between 0 and 100.

Only evaluate information actually present in the resume.
Do not invent qualifications, experience, skills, or achievements.

Return a JSON object with these fields:

{{
    "ats_score": 0,
    "ats_breakdown": {{
        "structure_and_readability": 0,
        "skills_and_keywords": 0,
        "education_and_qualifications": 0,
        "projects_and_experience": 0,
        "achievements_and_impact": 0,
        "grammar_and_presentation": 0
    }},
    "ats_strengths": [
        "Strength 1"
    ],
    "ats_weaknesses": [
        "Weakness 1"
    ],
    "ats_improvements": [
        "Improvement 1"
    ],
    "candidate_summary": "Candidate summary",
    "education": ["Education details"],
    "skills_found": ["Skills"],
    "recommended_careers": [
        {{
            "role": "Job role",
            "reason": "Reason",
            "required_skills": ["Skills"]
        }}
    ],
    "missing_skills": ["Missing skills"],
    "learning_roadmap": [
        {{
            "month": "Month 1",
            "topic": "Topic",
            "tasks": ["Task 1", "Task 2"]
        }}
    ],
    "projects_to_build": ["Project ideas"],
    "resume_improvements": ["Suggestions"],
    "interview_preparation": ["Topics"]
}}

Important:
1. All ATS breakdown scores must be integers.
2. The breakdown must add up exactly to ats_score.
3. Do not penalize a fresher for not having work experience.
4. Do not assume the candidate is applying for a specific job.
5. Return valid JSON only.
"""

    try:

        response = ai_client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            text={
                "format": {
                    "type": "json_object"
                }
            }
        )

        result = response.output_text

        if not result:
            raise ValueError("AI returned an empty response")

        analysis = json.loads(result)

        # Validate ATS score
        score = analysis.get("ats_score")

        if not isinstance(score, int) or not 0 <= score <= 100:
            raise ValueError("Invalid ATS score")

        return analysis

    except HTTPException:
        raise

    except Exception as e:

        print("AI ANALYSIS ERROR:", repr(e))

        raise HTTPException(
            status_code=502,
            detail="AI resume analysis failed"
        )



# --------------------------------
# GET ATS SCORE BY RESUME ID
# --------------------------------

@app.get("/ats-score/{resume_id}")
def get_ats_score(resume_id: str):

    # Validate resume ID
    if not ObjectId.is_valid(resume_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid resume ID"
        )

    # Find resume analysis in MongoDB
    result = resume_collection.find_one(
        {"_id": ObjectId(resume_id)}
    )

    if not result:
        raise HTTPException(
            status_code=404,
            detail="Resume analysis not found"
        )

    # Get ATS information
    analysis = result.get("analysis", {})

    return {
        "resume_id": resume_id,
        "filename": result.get("filename"),
        "ats_score": analysis.get("ats_score"),
        "ats_breakdown": analysis.get("ats_breakdown"),
        "ats_strengths": analysis.get("ats_strengths"),
        "ats_weaknesses": analysis.get("ats_weaknesses"),
        "ats_improvements": analysis.get("ats_improvements")
    }
# --------------------------------
# GENERATE 10 MCQ MOCK TEST QUESTIONS
# --------------------------------

@app.post("/mock-test/{resume_id}")
def generate_mock_test(resume_id: str):

    # Validate resume ID
    if not ObjectId.is_valid(resume_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid resume ID"
        )

    # Get resume analysis
    resume = resume_collection.find_one(
        {"_id": ObjectId(resume_id)}
    )

    if not resume:
        raise HTTPException(
            status_code=404,
            detail="Resume analysis not found"
        )

    analysis = resume.get("analysis", {})

    candidate_info = {
        "summary": analysis.get("candidate_summary", ""),
        "skills": analysis.get("skills_found", []),
        "education": analysis.get("education", []),
        "projects": analysis.get("projects_to_build", []),
        "interview_preparation": analysis.get(
            "interview_preparation", []
        )
    }

    prompt = f"""
You are an expert technical interviewer.

Generate exactly 10 multiple-choice questions
for the candidate based on their resume.

Candidate information:
{json.dumps(candidate_info, indent=2)}

Question distribution:
- 4 technical questions
- 3 project-based questions
- 2 practical problem-solving questions
- 1 HR or career-related question

Each question must have:
- A unique ID from 1 to 10
- A question
- Exactly 4 options
- Exactly 1 correct answer
- A short explanation of the correct answer

Return valid JSON only in this format:

{{
    "test_title": "CareerPlot AI Mock Test",
    "questions": [
        {{
            "id": 1,
            "category": "Technical",
            "difficulty": "Easy",
            "question": "What is Python?",
            "options": {{
                "A": "A programming language",
                "B": "An operating system",
                "C": "A database",
                "D": "A web browser"
            }},
            "correct_answer": "A",
            "explanation": "Python is a programming language."
        }}
    ]
}}

Rules:
1. Generate exactly 10 questions.
2. Every question must have exactly 4 options.
3. Use option labels A, B, C, D.
4. Only one option must be correct.
5. Questions must be relevant to the candidate's resume.
6. Do not invent skills or experience.
7. Do not repeat questions.
8. Return valid JSON only.
"""

    try:

        response = ai_client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            text={
                "format": {
                    "type": "json_object"
                }
            }
        )

        result = response.output_text

        if not result:
            raise ValueError("AI returned an empty response")

        mock_test = json.loads(result)

        questions = mock_test.get("questions", [])

        if len(questions) != 10:
            raise ValueError(
                "AI did not generate exactly 10 questions"
            )

        # Validate options and correct answers
        for question in questions:

            options = question.get("options", {})

            if set(options.keys()) != {"A", "B", "C", "D"}:
                raise ValueError("Invalid MCQ options")

            if question.get("correct_answer") not in options:
                raise ValueError("Invalid correct answer")

        # Save test in MongoDB
        document = {
            "resume_id": resume_id,
            "questions": questions,
            "created_at": datetime.now(timezone.utc)
        }

        inserted = mock_test_collection.insert_one(document)

        # Do not expose answers to the candidate
        public_questions = []

        for question in questions:

            public_questions.append({
                "id": question["id"],
                "category": question["category"],
                "difficulty": question["difficulty"],
                "question": question["question"],
                "options": question["options"]
            })

        return {
            "message": "MCQ mock test generated successfully",
            "test_id": str(inserted.inserted_id),
            "resume_id": resume_id,
            "total_questions": 10,
            "questions": public_questions
        }

    except HTTPException:
        raise

    except Exception as e:

        print("MOCK TEST ERROR:", repr(e))

        raise HTTPException(
            status_code=502,
            detail="Mock test generation failed"
        )
# --------------------------------
# EVALUATE MCQ MOCK TEST
# --------------------------------

@app.post("/evaluate-mcq")
def evaluate_mcq(data: MCQAnswers):

    if not ObjectId.is_valid(data.resume_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid resume ID"
        )

    if not ObjectId.is_valid(data.test_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid test ID"
        )

    # Find mock test
    mock_test = mock_test_collection.find_one({
        "_id": ObjectId(data.test_id),
        "resume_id": data.resume_id
    })

    if not mock_test:
        raise HTTPException(
            status_code=404,
            detail="Mock test not found"
        )

    questions = mock_test["questions"]

    # Require answers to all 10 questions
    if len(data.answers) != 10:
        raise HTTPException(
            status_code=400,
            detail="Please answer all 10 questions"
        )

    correct = 0
    feedback = []

    for question in questions:

        question_id = question["id"]

        selected = data.answers.get(question_id, "").upper()

        correct_answer = question["correct_answer"]

        is_correct = selected == correct_answer

        if is_correct:
            correct += 1

        feedback.append({
            "question_id": question_id,
            "question": question["question"],
            "selected_answer": selected,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "explanation": question["explanation"]
        })

    score = correct * 10

    result = {
        "total_questions": 10,
        "correct_answers": correct,
        "wrong_answers": 10 - correct,
        "score": score,
        "percentage": score,
        "feedback": feedback
    }

    # Save result in MongoDB
    mock_test_collection.update_one(
        {"_id": ObjectId(data.test_id)},
        {
            "$set": {
                "evaluation": result,
                "evaluated_at": datetime.now(timezone.utc)
            }
        }
    )

    return {
        "message": "MCQ test evaluated successfully",
        "resume_id": data.resume_id,
        "test_id": data.test_id,
        "result": result
    }


# --------------------------------
# 9. DELETE ANALYSIS
# --------------------------------

@app.delete("/analysis/{resume_id}")
def delete_analysis(resume_id: str):

    if not ObjectId.is_valid(resume_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid resume ID"
        )

    result = resume_collection.delete_one(
        {"_id": ObjectId(resume_id)}
    )

    if result.deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found"
        )

    return {
        "message": "Analysis deleted successfully"
    }