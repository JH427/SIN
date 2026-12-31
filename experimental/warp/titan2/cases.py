"""Fixed synthetic windows. Include code-28 separately as a positive control."""


def prompts():
    for i, (name, query) in enumerate(
        [
            ("cache", "Which entries need to be invalidated after a version bump?"),
            ("lease", "List the leases that will expire first."),
            ("batch", "Write a Python function that returns the count by state."),
            ("index", "Give an SQL query to find missing sequence numbers."),
        ]
    ):
        yield (
            name,
            "".join(
                f"{name} {j}: region={j % 7}, version={j // 4}, state={'active' if j % 5 else 'pending'}, ttl={50 + (i + 7) * j % 101}\n"
                for j in range(40)
            )
            + query
            + "\n",
        )
    for lang, task in [
        ("python", "def sparse_histogram(samples, edges):\n"),
        ("javascript", "function decodeRunLengths(pairs) {\n"),
        ("rust", "fn is_sorted_descending(xs: &[u32]) -> bool {\n"),
        ("go", "func HasDuplicateKeys(keys []string) bool {\n"),
    ]:
        yield (
            lang,
            "".join(
                f"// module_{j}: deterministic {lang} library, checked input sizes, no disk or network access.\n"
                for j in range(36)
            )
            + "// Implement the next function without importing packages.\n"
            + task,
        )
    for lang, sentence, task in [
        (
            "es",
            "El equipo mide el caudal de un canal al amanecer.",
            "Describe dos posibles causas de un error de medición.",
        ),
        (
            "fr",
            "La station mesure les vibrations du pont.",
            "Propose une méthode simple pour détecter les anomalies.",
        ),
        (
            "de",
            "Ein Sensor misst die Temperatur im Keller.",
            "Beschreibe eine einfache Prüfung der Messwerte.",
        ),
        (
            "ja",
            "観測所で毎朝、風速を記録します。",
            "データに欠損がある場合の対処法を説明してください。",
        ),
    ]:
        yield (
            lang,
            "".join(f"{j}: {sentence} [{(17 * j) % 61}]\n" for j in range(45))
            + task
            + "\n",
        )
