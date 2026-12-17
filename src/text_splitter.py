
import re


def split_text(text, chunk_size=100, overlap=20):

    # Split text into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        sentence_word_count = len(sentence.split())

        # If adding the sentence exceeds chunk size,
        # save the current chunk first.
        if current_word_count + sentence_word_count > chunk_size:

            if current_chunk:
                chunks.append(" ".join(current_chunk))

            # Retain previous sentences for overlap
            overlap_sentences = []
            overlap_word_count = 0

            for previous_sentence in reversed(current_chunk):

                previous_count = len(previous_sentence.split())

                if overlap_word_count + previous_count > overlap:
                    break

                overlap_sentences.insert(0, previous_sentence)
                overlap_word_count += previous_count

            current_chunk = overlap_sentences
            current_word_count = overlap_word_count

        current_chunk.append(sentence)
        current_word_count += sentence_word_count

    # Add the final chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
