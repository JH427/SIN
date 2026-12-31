"""Fixed synthetic inputs. No files, live requests or private corpora."""

# Three domains with shared syntax, plus a language-transfer stress test.
TRAIN = {
    'code': [
        'def sum_even_numbers(values):\n',
        'def count_vowels(text):\n',
        'def reverse_words(sentence):\n',
        'def is_palindrome(word):\n',
        'def merge_sorted_lists(left, right):\n',
        'def flatten_nested_lists(items):\n',
        'def count_frequencies(items):\n',
        'def remove_duplicates(sequence):\n',
        'def find_longest_word(sentence):\n',
    ],
    'structured': [
        ''.join(f'{dst}[{i}] = {fn}({src}[{i}])\n' for i in range(6))
        for dst,fn,src in [('items','clean','raw'),('values','scale','data'),('tags','strip','labels')]
    ] + [
        ''.join(f'{name} {i}: {status}\n' for i in range(1,7))
        for name,status in [('Crate','sealed'),('Line','active'),('Zone','open')]
    ] + [
        ''.join(f'{{"{key}":{i},"valid":true}}\n' for i in range(6))
        for key in ['record','slot','index']
    ],
    'prose': [
        'The last tram of the evening stopped at a station that had no name. ',
        'In the pocket of the borrowed coat I found a note that read, ',
        'When the gardener turned the key, the greenhouse began to ',
        'The harbour master kept a notebook of ships that never ',
        'At dawn the baker placed a small wooden box on ',
        'The little brass compass always pointed towards ',
        'The river had frozen overnight, and on its surface ',
        'On the first warm morning in March, the town clock ',
        'An apprentice at a violin shop discovered that one of the strings ',
    ],
    'language': [
        'Explica en español cómo se forman las nubes.\n',
        'Explica en español por qué flotan los barcos.\n',
        'Explica en español cómo se hace el pan.\n',
        'Explique en français pourquoi les feuilles changent de couleur.\n',
        'Explique en français comment fonctionne une boussole.\n',
        'Explique en français comment se forme la neige.\n',
        'Erkläre auf Deutsch, warum ein Regenbogen entsteht.\n',
        'Erkläre auf Deutsch, wie ein Fahrrad funktioniert.\n',
        'Erkläre auf Deutsch, warum Eis auf Wasser schwimmt.\n',
    ]}

TEST = {
    'code': ['def group_by_first_letter(names):\n','def rotate_list_left(values, steps):\n','def running_average(samples):\n'],
    'structured': [
        ''.join(f'output[{i}] = transform(source[{i}])\n' for i in range(7)),
        ''.join(f'Panel {i}: ready\n' for i in range(3,10)),
        ''.join(f'{{"ticket":{i},"valid":true}}\n' for i in range(2,9)),
    ],
    'prose': ['The lighthouse keeper saw a second light in the fog. It was ', 'When I opened the old atlas, a pressed flower fell onto ', 'The last passenger on the mountain train carried only '],
    'language': ['Explica en español cómo funciona una batería.\n','Explique en français pourquoi le ciel est bleu.\n','Erkläre auf Deutsch, wie ein Spiegel entsteht.\n'],
}
