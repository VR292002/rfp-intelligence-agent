import os
from anthropic import Anthropic
from dotenv import load_dotenv
import json

load_dotenv()

client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

def generate_rag_answer(question, context_chunks):

    context_text = ""

    for chunk in context_chunks:
        context_text += chunk["text"] + "\n\n"

    prompt = f"""
You are an enterprise RFP analysis assistant.

Answer the user's question ONLY using the provided context.

If the answer is not in the context, say:
"I could not find this information in the RFP."

Context:
{context_text}

Question:
{question}
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.content[0].text




def extract_requirements_with_claude(rfp_text: str):

    prompt = f"""
You are an enterprise RFP analysis assistant.

Extract all requirements from the RFP.

Return ONLY valid JSON.

Required schema:

[
  {{
    "id": "REQ-001",
    "category": "Functional | Technical | Compliance | Commercial | Evaluation",
    "description": "...",
    "priority": "Mandatory | High | Medium | Low",
    "source_ref": "section reference"
  }}
]

RFP TEXT:
{rfp_text}
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=2000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text_response = response.content[0].text

    cleaned_response = text_response.strip()

    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response.replace("```json", "")
        cleaned_response = cleaned_response.replace("```", "")

    start = cleaned_response.find("[")
    end = cleaned_response.rfind("]") + 1

    json_text = cleaned_response[start:end]

    return json.loads(json_text)



def generate_response_outline(requirements, risks):

    prompt = f"""
You are an enterprise solutions architect.

Generate a professional RFP response outline.

Requirements:
{requirements}

Risks:
{risks}

Generate:
1. Executive Summary
2. Technical Approach
3. Security & Compliance
4. Implementation Plan
5. Risk Mitigations
6. Pricing Considerations
7. Open Questions

Return clean markdown.
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=2000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.content[0].text


def analyze_risks_with_claude(rfp_text, requirements):

    prompt = f"""
You are a risk and compliance analyst for enterprise RFPs.

Analyze the RFP text and extracted requirements.

Identify risks related to:
- SOC 2
- ISO 27001
- data residency
- PII retention
- encryption
- SLA traps
- IP ownership
- ambiguous evaluation criteria
- aggressive timelines
- commercial/legal risk

Return ONLY valid JSON.

Required schema:

[
  {{
    "type": "Compliance | Security | SLA | Legal | Commercial | Timeline | Ambiguity",
    "severity": "Red | Amber | Green",
    "description": "...",
    "source_ref": "section reference"
  }}
]

RFP TEXT:
{rfp_text}

EXTRACTED REQUIREMENTS:
{requirements}
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=2000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text_response = response.content[0].text.strip()

    if text_response.startswith("```json"):
        text_response = text_response.replace("```json", "")
        text_response = text_response.replace("```", "")

    start = text_response.find("[")
    end = text_response.rfind("]") + 1

    json_text = text_response[start:end]

    return json.loads(json_text)



def score_requirements_with_claude(requirements):

    capability_context = """
IdeaBox AI capabilities:
- SOC 2 Type II roadmap in progress
- AWS deployment support
- Multi-tenant architecture
- Audit logging support
- Encryption at rest and transit
- Financial services deployment experience
- Standard SLA: 99.9%
"""

    prompt = f"""
You are an enterprise solution architect.

Evaluate each requirement against IdeaBox AI capabilities.

Return ONLY valid JSON.

Required schema:

[
  {{
    "req_id": "REQ-001",
    "status": "Met | Partial | Gap",
    "confidence": 0.85,
    "justification": "...",
    "source_ref": "capability reference"
  }}
]

CAPABILITIES:
{capability_context}

REQUIREMENTS:
{requirements}
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=2000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    text_response = response.content[0].text.strip()

    if text_response.startswith("```json"):
        text_response = text_response.replace("```json", "")
        text_response = text_response.replace("```", "")

    start = text_response.find("[")
    end = text_response.rfind("]") + 1

    json_text = text_response[start:end]

    return json.loads(json_text)


def detect_competitive_signals_with_claude(rfp_text, requirements):

    prompt = f"""
You are a competitive intelligence analyst reviewing an enterprise RFP.

Detect:
- vendor-specific language
- incumbent vendor hints
- requirements that seem tailored to a competitor
- named platforms like Salesforce, ServiceNow, Microsoft, AWS, Databricks, Snowflake
- unusual feature requirements that may imply evaluation bias

Return ONLY valid JSON.

Required schema:

[
  {{
    "signal": "...",
    "affected_requirement_id": "REQ-001 or null",
    "severity": "High | Medium | Low",
    "source_ref": "section reference"
  }}
]

RFP TEXT:
{rfp_text}

REQUIREMENTS:
{requirements}
"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    cleaned_response = response.content[0].text.strip()

    start = cleaned_response.find("[")
    end = cleaned_response.rfind("]") + 1

    json_text = cleaned_response[start:end]

    return json.loads(json_text)