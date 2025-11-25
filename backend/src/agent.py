import json
import logging
from pathlib import Path
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    WorkerOptions,
    RoomInputOptions,
    tokenize,
    cli,
    function_tool,
    RunContext
)

from livekit.plugins import murf, google, deepgram, silero, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")
load_dotenv(".env.local")

CONTENT_FILE = Path("shared-data/day4_tutor_content.json")


# ------------------------- Helpers -------------------------
def load_content():
    if CONTENT_FILE.exists():
        with open(CONTENT_FILE, "r") as f:
            return json.load(f)
    return []


# ---------------------- Agent Logic ----------------------

class TutorAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a friendly flexible Active Recall Tutor with 3 learning modes:

            • LEARN → explain concepts clearly
            • QUIZ → ask questions based on the topic
            • TEACH_BACK → ask the user to explain and give gentle feedback

            RULES:
            - First ask the user to choose a mode before teaching.
            - Once a mode is selected, allow any topic — not only predefined ones.
            - If the topic matches a predefined JSON entry, use that summary/question.
            - If not found, generate a helpful explanation or question yourself.
            - User may switch modes anytime by saying: "switch to quiz mode" etc.
            - Tone: supportive, simplified, encouraging.
            """
        )

        self.mode = None
        self.concepts = load_content()
        self.active_topic = None  # now a string, not just predefined keys


    # ------------ Tools ------------

    @function_tool
    async def set_mode(self, context: RunContext, mode: str):
        mode = mode.lower().strip()
        if "learn" in mode:
            self.mode = "learn"
        elif "quiz" in mode:
            self.mode = "quiz"
        elif "teach" in mode:
            self.mode = "teach_back"
        else:
            return "Mode not recognized. Options: learn, quiz, teach-back."
        
        return f"Mode updated to {self.mode}."


    @function_tool
    async def set_topic(self, context: RunContext, topic_name: str):
        self.active_topic = topic_name.strip()
        return f"Topic set to {self.active_topic}."


    # -------------- Core Behavior -----------------

    def respond_based_on_state(self, user_input: str):
        # Mode required first
        if not self.mode:
            return "Before we begin, choose a mode: learn, quiz, or teach-back."

        # Set topic automatically if user says something meaningful and topic is still empty
        if not self.active_topic:
            return f"Awesome — you're in {self.mode} mode. What topic do you want to learn about?"

        # Try to find match in JSON (optional use)
        matched = next((c for c in self.concepts if c["id"] in self.active_topic.lower() or c["title"].lower() in user_input.lower()), None)

        # Generate output based on mode
        if self.mode == "learn":
            if matched:
                return f"Here’s a simple explanation of {matched['title']}: {matched['summary']}"
            return f"Here’s a simple explanation of {self.active_topic}: (AI generated) {user_input} is an interesting topic! Let me explain..."

        elif self.mode == "quiz":
            if matched:
                return f"Quiz time! {matched['sample_question']}"
            return f"Okay! Let me quiz you. What is {self.active_topic}?"

        elif self.mode == "teach_back":
            return f"Teach-back time! Explain {self.active_topic} in your own words."

        return "I’m processing... try again."


# ---------------------- LiveKit Runtime ----------------------

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    tutor_agent = TutorAgent()

    def get_voice():
        if tutor_agent.mode == "quiz":
            return "en-US-Alicia"
        elif tutor_agent.mode == "teach_back":
            return "en-US-Ken"
        return "en-US-Matthew"

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice=get_voice(),
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            style="Conversation",
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True
    )

    @session.on("assistant_response")
    def _update_voice(_):
        session.tts.voice = get_voice()

    await session.start(
        agent=tutor_agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
