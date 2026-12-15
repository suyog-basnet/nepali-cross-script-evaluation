"""Generate traceable spelling and code-switch variants from training rows alone."""
import re
from collections import Counter
from dataset import ROOT, SPLITS, norm, read_csv, save_csv, save_json


# A spelling edit can change the spelling of a negation but retains its polarity.
SPELLING = {'chha': 'cha', 'cha': 'xa', 'xa': 'chha', 'chhaina': 'chaina',
            'chaina': 'xaina', 'xaina': 'chhaina', 'pani': 'pni', 'pni': 'pani',
            'dherai': 'dheraii', 'bhayo': 'vayo', 'vayo': 'bhayo', 'garxa': 'garcha',
            'garcha': 'garxa', 'sathi': 'saathi', 'manche': 'manchhe', 'ramro': 'raamro',
            'vako': 'bhako', 'bhako': 'vako', 'malai': 'malaii', 'mero': 'meroo'}
SWITCH = {'desh': 'country', 'sathi': 'friend', 'sathiharu': 'friends', 'samachar': 'news',
          'geet': 'song', 'sarkar': 'government', 'manche': 'person', 'janata': 'public',
          'samaya': 'time', 'parivar': 'family', 'prasna': 'question', 'uttar': 'answer',
          'sansar': 'world', 'jindagi': 'life', 'neta': 'leader', 'samasya': 'problem',
          'sabai': 'everyone', 'deshma': 'country ma', 'paisa': 'money', 'ghar': 'home',
          'khel': 'game', 'kura': 'thing', 'aaja': 'today', 'saathi': 'friend'}
NEPALI = set('ko ka ki ra ma ho ni le lai cha xa pani chha yo ta nai tei haru mero timi mero hami hunxa huncha bhayo vayo jasto ramro'.split())
WORD = re.compile(r'\b[A-Za-z]+\b')


def variants(train):
    known = {norm(r['text']) for r in train}
    output = []
    for r in train:
        if r['script'] != 'romanized':
            continue
        words = list(WORD.finditer(r['text']))
        anchors = {w[0].lower() for w in words} & NEPALI
        for kind, table in [('spelling', SPELLING), ('code_switch', SWITCH)]:
            if kind == 'code_switch' and not anchors:
                continue
            for w in words:
                token = w[0].lower()
                if token not in table:
                    continue
                text = r['text'][:w.start()] + table[token] + r['text'][w.end():]
                key = norm(text)
                if key not in known:
                    output.append({**r, 'id': f'{kind}_{r["id"]}', 'text': text,
                                   'parent_id': r['id'], 'augmentation': kind})
                    known.add(key)
                    break
    return output


if __name__ == '__main__':
    rows = variants(read_csv(SPLITS['train']))
    save_csv(ROOT / 'data/augmented/train_variants.csv', rows)
    counts = dict(Counter(r['augmentation'] for r in rows))
    save_json(ROOT / 'reports/augmentation.json', counts)
    print(counts)
