# nvidia llm XMPP Bot

This is just a little bot I made, honestly just wanted alt text to describe images when I cant open them in public
(for moderation). It's based on my gemini-xmpp bot, but different api

### Use

- It will scan every url found, and respond to the ones that are supported images
- messages starting with its displayname it will respond to.
- use `{displayname}, forget` to clear context window
- use `{displayname}, help` to get back here

### Login details

```json
{
  "nvidia-api": "[REDACTED]"
```

API token for nvidia, as per the nvidia api docs

```json
    "max_file_len": 10
```

Maximum file size (in megabytes) of the images to download and send to the gemini api

```json
    "jid": "gemini@pain.agency",
```

JID (string) with localpart and server for the bot

```json
    "password": "[REDACTED]",
    "displayname": "gemini",
```

Password and Displayname for the bot's login

```json
    "rooms": [
        "testing@group.pain.agency",
        "chaos@group.pain.agency",
    ]
}
```

List of rooms/mucs to join on startup