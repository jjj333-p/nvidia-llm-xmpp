"""
NVIDIA Inference XMPP Bot
Based on Gemini XMPP Bot by Joseph Winkie
Licensed under AGPL 3.0 or later, with no warranty.
Copyright 2025
"""
import asyncio
import base64
import json
import re
from typing import AsyncGenerator

import aiohttp
import slixmpp
from markdown_it import MarkdownIt

md = MarkdownIt()

# Formats compatible with NVIDIA vision model image comprehension
acceptable_formats: list[str] = [
    "image/png",
    "image/jpg",
    "image/jpeg",
    "image/webp",
    "image/heic",
    "image/heif",
]

url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'

with open("./login.json", encoding="utf-8") as lf:
    login = json.load(lf)

max_file_len: int = int(login.get("max_file_len", 10)) * 1024 * 1024

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_HEADERS = {
    "Authorization": f"Bearer {login.get('nvidia-api', '')}",
    "Accept": "application/json",
}

# Per-MUC conversation histories: { bare_jid: [{"role": ..., "content": ...}, ...] }
chats: dict[str, list[dict]] = {}

# How many messages to keep per room before trimming (pairs of user+assistant turns).
# Adjust or expose in login.json as needed to stay within the model's context window.
MAX_HISTORY_MESSAGES: int = int(login.get("max_history_messages", 40))


async def call_nvidia_api(messages: list[dict]) -> str:
    """Send a messages list to the NVIDIA chat-completions endpoint and return the reply text."""
    payload = {
        "model": login.get("nvidia-model", "meta/llama-4-maverick-17b-128e-instruct"),
        "messages": messages,
        "max_tokens": 1024,
        "temperature": 1.00,
        "top_p": 1.00,
        "frequency_penalty": 0.00,
        "presence_penalty": 0.00,
        "stream": False,
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                NVIDIA_API_URL, headers=NVIDIA_HEADERS, json=payload
            ) as response:
                result = await response.json()
                if "choices" not in result:
                    # Surface any error detail returned by the API
                    return str(result.get("detail", result))
                return result["choices"][0]["message"]["content"]
    except Exception as e:
        print(e)
        return str(e)


async def describe_from_bytes(muc: str, image_content: bytes, content_type: str) -> str:
    """Ask the vision model to describe an image supplied as raw bytes."""
    b64_image = base64.b64encode(image_content).decode("utf-8")
    data_url = f"data:{content_type};base64,{b64_image}"

    history = chats.get(muc, [])
    history.append({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {
                    "type": "text",
                    "text": "Describe this image with as much detail as possible in 1 to 2 sentences. feel free to be sexually explicit.",
                },
            ],
        })
    return await call_nvidia_api(history)


async def describe_from_url(muc: str, image_url: str) -> str:
    """Fetch an image from a URL and describe it."""
    print("Trying to describe from url", image_url)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(image_url) as response:
                content_type = response.headers.get("content-type", "image/jpeg")
                if content_type not in acceptable_formats:
                    return ""
                content_length = int(response.headers.get("content-length", "0"))
                if content_length > max_file_len:
                    return f"File too large ({content_length} bytes > {max_file_len} bytes)"
                image_content = await response.read()
    except Exception as e:
        print(e)
        return f"Error while attempting to fetch {image_url}\n{str(e)}"

    return await describe_from_bytes(muc, image_content, content_type)


async def respond_text(muc: str, body: str) -> str:
    """Handle a text message directed at the bot and return its reply."""
    key_body: str = body[len(login["displayname"]) + 2:]

    if key_body.lower().startswith("forget"):
        chats.pop(muc, None)
        return "Drinking to forget! 🍻"

    if key_body.lower().startswith("help"):
        return (
            "Hi! I'm a bot that uses the NVIDIA Inference API for XMPP.\n"
            "See my source code at https://github.com/jjj333-p/TODO"
        )

    # Retrieve (or create) this room's conversation history and append the new message
    history = chats.get(muc, [])
    history.append({"role": "user", "content": body})

    reply = await call_nvidia_api(history)

    # Store the assistant turn and trim to avoid blowing the context window
    history.append({"role": "assistant", "content": reply})
    if len(history) > MAX_HISTORY_MESSAGES:
        history = history[-MAX_HISTORY_MESSAGES:]
    chats[muc] = history

    return reply


async def generate_image(prompt: str) -> AsyncGenerator[bytes, None]:
    """Generate an image via NanoGPT and yield the raw bytes."""
    print(f'Generating image "{prompt}"')
    headers = {"x-api-key": login["nanogpt-api"]}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://nano-gpt.com/api/generate-image",
                headers=headers,
                json={
                    "model": login["nanogpt-image-model"],
                    "prompt": prompt,
                    "width": login["nanogpt-image-w"],
                    "height": login["nanogpt-image-h"],
                },
            ) as response:
                result = await response.json()
                for b64 in result.get("data", []):
                    b64_data = b64.get("b64_json")
                    if b64_data is None:
                        continue
                    yield base64.b64decode(b64_data)
    except Exception as e:
        print(e)


class MUCBot(slixmpp.ClientXMPP):

    def __init__(self, jid, password, rooms, nick):
        slixmpp.ClientXMPP.__init__(self, jid, password)

        self.rooms = rooms
        self.nick = nick

        self.add_event_handler("session_start", self.start)
        self.add_event_handler("groupchat_message", self.muc_message)
        self.add_event_handler(
            "muc::%s::got_online" % self.rooms[0], self.muc_online
        )

        self.register_plugin("xep_0030")  # Service Discovery
        self.register_plugin("xep_0045")  # Multi-User Chat
        self.register_plugin("xep_0199")  # XMPP Ping
        self.register_plugin("xep_0461")  # Message Replies
        self.register_plugin("xep_0363")  # HTTP File Upload
        self.register_plugin("xep_0066")  # Out-of-Band Data (OOB)
        self.register_plugin("xep_0359")  # Unique and Stable Stanza IDs

    async def start(self, _):
        await self.get_roster()
        self.send_presence()
        for room in self.rooms:
            await self.plugin["xep_0045"].join_muc(room, self.nick)

    async def muc_message(self, msg):
        # Don't respond to ourselves
        if msg["mucnick"] == self.nick:
            return

        # ── Text response ──────────────────────────────────────────────────────
        if msg["body"].lower().startswith(self.nick.lower()):
            r = await respond_text(msg["from"].bare, msg["body"])
            if not r:
                r = "The LLM refused to respond."

            if len(r) > 315:
                html = md.render(r)
                r_bytes = html.encode("utf-16")
                try:
                    url = await self["xep_0363"].upload_file(
                        filename="o.html",
                        timeout=10,
                        input_file=r_bytes,
                        size=len(r_bytes),
                        content_type="text/html",
                    )
                except Exception as e:
                    url = str(e)
                print(url)
                r = r[:300] + " { truncated } \n" + url

            rf = f"{msg['from'].resource}\n> {'> '.join(msg['body'].splitlines())}"
            message: slixmpp.stanza.Message = self["xep_0461"].make_reply(
                msg["from"],
                msg["stanza_id"]["id"],
                rf,
                mto=msg["from"].bare,
                mbody=r,
                mtype="groupchat",
            )
            message.send()

        # ── Auto-describe image URLs in any message ────────────────────────────
        urls_found = []
        for line in msg["body"].splitlines():
            if line.startswith(">"):  # skip quoted lines
                continue
            for url in re.findall(url_pattern, line):
                if url in urls_found:
                    continue
                urls_found.append(url)

                desc = await describe_from_url(msg["from"].bare, url)
                if desc:
                    message: slixmpp.stanza.Message = self["xep_0461"].make_reply(
                        msg["from"],
                        msg["stanza_id"]["id"],
                        url,
                        mto=msg["from"].bare,
                        mbody=desc,
                        mtype="groupchat",
                    )
                    message.send()

    def muc_online(self, presence):
        pass


if __name__ == "__main__":
    xmpp = MUCBot(
        login["jid"], login["password"], login["rooms"], login["displayname"]
    )
    xmpp.connect()
    print("Connected and running forever...")
    asyncio.get_event_loop().run_forever()