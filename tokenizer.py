UNKNOWN_TOKEN = "<UNK>"

def build_vocabulary(text):
    tokens = sorted(set(text))
    tokens.append(UNKNOWN_TOKEN)

    token_to_id = {}
    id_to_token = {}

    for token_id, token in enumerate(tokens):
        token_to_id[token] = token_id
        id_to_token[token_id] = token

    return token_to_id, id_to_token

def encode(text, token_to_id):
    unknown_id = token_to_id[UNKNOWN_TOKEN]
    token_ids = []

    for character in text:
        token_id = token_to_id.get(character, unknown_id)
        token_ids.append(token_id)

    return token_ids

def decode(token_ids, id_to_token):
    tokens = []

    for token_id in token_ids:
        token = id_to_token[token_id]
        tokens.append(token)

    return "".join(tokens)
