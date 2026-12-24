"""Binary overlap k-nearest-neighbor classification on generated text only."""
from collections import Counter, defaultdict
from random import Random

SEED, DOCUMENTS, CASES, K = 7319, 160, 48, 3
LABELS = ('amber', 'cobalt', 'jade', 'rose')


def generate():
    rng = Random(SEED)
    docs = []
    for i in range(DOCUMENTS):
        label = LABELS[i % len(LABELS)]
        terms = [label] + ['w' + str(n) for n in rng.sample(range(96), 7)]
        if i < 32:
            terms.append('tie' + str(i // 8))
        docs.append((label, ' '.join(terms)))
    queries = []
    for i in range(CASES):
        if i % 6 == 4:
            kind, words = 'tie', ['tie' + str((i // 6) % 4)]
        elif i % 6 == 5:
            kind, words = 'negative', ['absent']
        else:
            _, text = docs[rng.randrange(DOCUMENTS)]
            kind, words = 'regular', rng.sample(text.split()[:8], 3)
        # A unique out-of-vocabulary token makes the ordered manifest unambiguous.
        queries.append((kind, ' '.join([*words, words[0], 'q' + str(i)])))
    return tuple(docs), tuple(queries)


def oracle(docs, queries):
    """Independent reference: enumerate integer scores and select one best at a time."""
    vocab = [set(text.split()) for _, text in docs]
    answers, nonzero = [], 0
    for _, text in queries:
        words = set(text.split())
        scores = [sum(word in terms for word in words) for terms in vocab]
        nonzero += sum(s > 0 for s in scores)
        neighbors = []
        for _ in range(K):
            best = max(scores)
            if best == 0:
                break
            j = scores.index(best)  # earliest document, independently of engine sort
            neighbors.append(j)
            scores[j] = 0
        votes = [docs[j][0] for j in neighbors]
        label = min(votes, key=lambda v: (-votes.count(v), v)) if votes else None
        answers.append({'ids': neighbors, 'label': label})
    return answers, nonzero


class Engine:
    def __init__(self, docs):
        self.docs = docs
        self.splits = self.visits = self.hits = 0

    def answer(self, pairs):
        self.hits += len(pairs)
        ids = [i for score, i in sorted(pairs, key=lambda p: (-p[0], p[1]))[:K]]
        votes = Counter(self.docs[i][0] for i in ids)
        label = min(votes, key=lambda v: (-votes[v], v)) if ids else None
        return {'ids': ids, 'label': label}


class Scan(Engine):
    def predict(self, text):
        words = set(text.split())
        self.visits += len(self.docs)
        self.splits += len(self.docs)
        return self.answer([(score, i) for i, (_, doc) in enumerate(self.docs)
                            if (score := len(words.intersection(doc.split())))])


class Cached(Engine):
    def __init__(self, docs):
        super().__init__(docs)
        self.terms = [frozenset(text.split()) for _, text in docs]
        self.splits = len(docs)

    def predict(self, text):
        words = set(text.split())
        self.visits += len(self.terms)
        return self.answer([(score, i) for i, terms in enumerate(self.terms)
                            if (score := len(words & terms))])


class Index(Engine):
    def __init__(self, docs):
        super().__init__(docs)
        self.postings = defaultdict(list)
        for i, (_, text) in enumerate(docs):
            for word in set(text.split()):
                self.postings[word].append(i)
        self.splits = len(docs)

    def predict(self, text):
        counts = Counter()
        for word in set(text.split()):
            counts.update(self.postings.get(word, ()))
        self.visits += len(counts)
        return self.answer([(s, i) for i, s in counts.items()])


PLANS = {'scan': Scan, 'cached': Cached, 'index': Index}
