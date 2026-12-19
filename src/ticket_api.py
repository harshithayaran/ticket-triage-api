from dotenv import load_dotenv
import os
import asyncio
import time
from openai import AsyncOpenAI, APIError, APITimeoutError, AuthenticationError
from fastapi import FastAPI, HTTPException, status as http_status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from contextlib import asynccontextmanager
load_dotenv()

MOCK_LLM = os.getenv("MOCK_LLM", "true").strip().lower() == "true"
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_TIMEOUT  = float(os.getenv("LLM_TIMEOUT"))

llm_client = AsyncOpenAI(
    api_key = LLM_API_KEY,
    base_url = LLM_BASE_URL,
    timeout = LLM_TIMEOUT
)

@asynccontextmanager
async def lifeSpan(app: FastAPI):
    print(f"Starting ticket-api with (MOCK_LLM {MOCK_LLM} and model {LLM_MODEL})")
    yield # <-- FastAPI runs and serves requests here
    await llm_client.close()
    print("Ticket-api closed successfully")
   
app = FastAPI(title="Prompt Library API", lifespan=lifeSpan) 
    
TICKETS = [
    {
        "id" : 1,
        "name" : "harshit",
        "subject" : "pcmc",
        "message" : "currently not in fine mood",
        "priority" : "high",
        "status" : "open",
        "customer_ip" : "192.168.1.42"
    },
    {
        "id" : 2,
        "name" : "pratibha",
        "subject" : "pcmc",
        "message" : "currently in good mood",
        "priority" : "low",
        "status" : "closed",
        "customer_ip" : "192.168.1.43"
    }
]

TONE_DICT = {
    "formal" : "polite, professional, business-grade support reply",
    "friendly" : "warm, empathetic, conversational support reply",
    "concise" : "direct, solution-focused reply in 2–3 short sentences"
}

class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name : str = Field(..., min_length=2, max_length=60)
    subject : str = Field(..., min_length=3, max_length=100)
    message : str = Field(..., min_length=10, max_length=1000)
    priority : str 
    
    @field_validator("priority")
    @classmethod
    def validatePriority(cls, value : str):
        cleaned = value.strip().lower()
        if cleaned not in ("low", "medium", "high"):
            raise ValueError("priority is not in low, medium and high")
        return cleaned
        
class TicketResponse(BaseModel):
    id : int
    name: str
    subject : str
    message : str
    priority : str
    status : str

class TicketListResponse(BaseModel):
    count : int
    tickets : list[TicketResponse]
    
class DraftReplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tone : str = "friendly"
    temperature : float = Field(default=0.3, ge=0.0, le=1)
    @field_validator("tone")
    @classmethod
    def validate(cls, value : str):
        cleaned = value.strip().lower();
        if cleaned not in ("formal", "friendly", "concise"):
            raise ValueError("tone not in formal, friendly and concise")     
        return cleaned   
        
class DraftReplyResponse(BaseModel):
    ticket_id : int
    tone : str
    model_used : str
    draft_reply : str
    latency_ms : float
    
class BatchDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_ids : list[int] = Field(..., min_length=1, max_length=5)
    tone : str = "friendly"
    temperature : float = Field(default=0.3, ge=0.0, le=1)
    
    @field_validator("tone")
    @classmethod
    def validate(cls, value):
        cleaned = value.strip().lower();
        if cleaned not in ("formal", "friendly", "concise"):                
            raise ValueError("tone not in formal, friendly and concise")     
        return cleaned
    
    
class BatchDraftResponse(BaseModel):
    count : int
    drafts : list[DraftReplyResponse]
    total_latency_ms : float
    
async def build_single_draft(
    ticket: dict,
    tone: str,
    temperature: float) -> DraftReplyResponse:
    start = time.perf_counter()
    ans, model = await generate_draft_reply(ticket=ticket, tone= tone, temperature=temperature)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return DraftReplyResponse(
        ticket_id=ticket["id"],
        tone=tone,
        model_used=model,
        draft_reply=ans,
        latency_ms=latency_ms
    )

async def generate_draft_reply(
    ticket : dict,
    tone : str,
    temperature : float) -> tuple[str, str]:
    system_inst : str = TONE_DICT[tone]
    user : str = f"Ticket name {ticket["name"]}, Ticket subject {ticket["subject"]}, Ticket priority {ticket["priority"]} AND Ticket message {ticket["message"]}"
    if MOCK_LLM == True:
        await asyncio.sleep(1.5)
        return user, "mock--llm-v1"
    else:
        try:
            completion = await llm_client.chat.completions.create(
                model = LLM_MODEL,
                temperature= temperature,
                messages=[
                    {"role" : "system", "content" : system_inst},
                    {"role" : "user", "content" : user}
                ]
            )
            answer = completion.choices[0].message.content or ""
            return answer, LLM_MODEL
        except APITimeoutError:
            raise HTTPException(
                status_code=http_status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"LLM provider timed out after {LLM_TIMEOUT}s.",
            )
        except AuthenticationError:
            raise HTTPException(
                status_code=http_status.HTTP_502_BAD_GATEWAY,
                detail="Upstream LLM provider rejected server credentials.",
            )
        except APIError as err:
            raise HTTPException(
                status_code=http_status.HTTP_502_BAD_GATEWAY,
                detail=f"Upstream LLM provider error: {err.message}",
            )
        
            
    
    
    
@app.get("/health")
def checkHealth():
    return {"status" : "ok", "MOCK_MODE" : MOCK_LLM}


@app.get("/tickets", response_model=TicketListResponse)
def getAllTickets(priority: str | None = None, status: str | None = None):
    result = TICKETS

    if priority is not None:
        filtered = []
        for ticket in result:
            if ticket["priority"].lower() == priority.strip().lower():
                filtered.append(ticket)
        result = filtered  # Save narrowed list INSIDE the if block

    if status is not None:
        filtered = []
        for ticket in result:
            if ticket["status"].lower() == status.strip().lower():
                filtered.append(ticket)
        result = filtered  # Narrow down whatever survived the priority filter

    return {"count": len(result), "tickets": result}

@app.get("/tickets/{ticket_id}", response_model = TicketResponse)
def getTicketById(ticket_id : int):
    result : list = []
    for ticket in TICKETS:
        if ticket["id"] == ticket_id:
            return ticket
    raise HTTPException(
        status_code=http_status.HTTP_404_NOT_FOUND,
        detail=f"Ticket with id {ticket_id} was not found.",
    )

@app.post("/tickets", response_model = TicketResponse, status_code = http_status.HTTP_201_CREATED,)
def createTicket(payload : TicketCreate):
    newTicket = {
        "id" : len(TICKETS) + 1,
        "name" : payload.name,
        "subject" : payload.subject,
        "message" : payload.message,
        "priority" : payload.priority,
        "status" : "open",
        "customer_ip" : "192.168.1.44"
    }
    TICKETS.append(newTicket)
    return newTicket
    
# Fix — fail fast cleanly right after the loop:
@app.post("/tickets/{ticket_id}/draft-reply", response_model=DraftReplyResponse)
async def draft_ticket_reply(ticket_id: int, payload: DraftReplyRequest):
    selected_ticket = None
    for ticket in TICKETS:
        if ticket["id"] == ticket_id:
            selected_ticket = ticket
            break

    if selected_ticket is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"Ticket with id {ticket_id} was not found.",
        )

    start = time.perf_counter()
    draft_reply, model_used = await generate_draft_reply(
        ticket=selected_ticket,
        tone=payload.tone,
        temperature=payload.temperature,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return DraftReplyResponse(
        ticket_id=ticket_id,
        tone=payload.tone,
        model_used=model_used,
        draft_reply=draft_reply,
        latency_ms=latency_ms,
    )


@app.post("/tickets/draft-batch", response_model=BatchDraftResponse)
async def processBatchRequest(payload: BatchDraftRequest):
    selected_tickets = []
    for req_id in payload.ticket_ids:
        matched_tickets = None
        for tk in TICKETS:
            if tk["id"] == req_id:
                matched_tickets = tk
        if matched_tickets is None:
            raise HTTPException(
                status_code=http_status.HTTP_404_NOT_FOUND,
                detail=f"Ticket with {req_id} was not found"
            )
        selected_tickets.append(matched_tickets)
        
    batch_start = time.perf_counter()
    tasks = [
        build_single_draft(
            ticket=tk,
            tone=payload.tone,
            temperature=payload.temperature
        )
        for tk in selected_tickets
    ]
    drafts = await asyncio.gather(*tasks)
    total_latency_ms = round((time.perf_counter() - batch_start) * 1000, 2)
    return BatchDraftResponse(
        count=len(drafts),
        drafts=drafts,
        total_latency_ms=total_latency_ms
    )