"""New synthetic raw completions. Thirty distinct prompts per domain."""

CODE = """def interleave_strings(a, b):
def check_bracket_balance(expr):
def parse_positive_integer(value):
def word_bigrams(tokens):
def distance_between_points(x, y):
def max_consecutive_ones(bits):
def base36_encode(number):
def common_prefix(strings):
def chunked(iterable, size):
def second_highest_unique(scores):
function clamp(value, low, high) {
function zipArrays(xs, ys) {
function formatDuration(seconds) {
function isLeapYear(year) {
function deepClone(obj) {
function kebabToCamel(text) {
function extractLinks(html) {
function sumCartPrices(cart) {
function sortByDate(events) {
function removeBlankLines(text) {
fn count_ascii_digits(input: &str) -> usize {
fn median_sorted(values: &[i64]) -> f64 {
fn fibonacci_iter(n: u32) -> u64 {
fn xor_bytes(a: &[u8], b: &[u8]) -> Vec<u8> {
fn gcd(mut a: u64, mut b: u64) -> u64 {
fn is_prime(n: u32) -> bool {
fn to_hex(bytes: &[u8]) -> String {
fn split_at_first_colon(line: &str) -> Option<(&str, &str)> {
fn dot_product(u: &[f32], v: &[f32]) -> f32 {
fn invert_bits(input: &[bool]) -> Vec<bool> {"""

PROSE = """A century after the volcano fell silent, a surveyor discovered that
Everyone in our village knows the rule about the blue door:
My grandmother never told us where she learned to fly, but
The museum was closed on Mondays, so the footsteps in the gallery
An unsigned invitation arrived at the embassy just before
Under the floorboards of the abandoned theatre, someone had hidden
The first photograph taken from the new satellite showed a strange
All winter the wolves had kept their distance. Then one evening
The pianist stopped halfway through the concert and asked the audience
A ferry sailed through the desert once every seven years. Its captain
Our new neighbor built a telescope out of discarded glass and
The library had a special shelf for books that had not yet been
Halfway across the bridge, I heard someone calling my name from
At the edge of the orchard stood a broken statue of a woman holding
The inventor promised that his mechanical bird would never
In a city where everyone wore masks, the portrait painter
The first time I saw the northern lights I was standing on
An hour before the race began, the mechanic noticed a crack in
There was a map on the back of every playing card, but only
After the tide receded, hundreds of tiny silver bells appeared on
A boy in a yellow raincoat climbed the hill carrying
Each spring a single letter arrived from the expedition, always dated
When the astronauts returned, the first question they asked was
The old hotel was empty except for a guest who insisted that
For as long as she could remember, the potter had dreamed of
The day the wind stopped blowing, the miller finally understood why
A sound engineer recording the rain in a forest heard
Every afternoon at exactly three, the entire market fell silent for
In the middle of the chess tournament, the youngest player suddenly
Nobody had seen the mountain guide since the night he took"""

LANGUAGE = """¿Por qué se oxida el hierro?
Describe cómo se fabrica el papel reciclado.
¿Qué ocurre durante un eclipse solar?
Explica la diferencia entre masa y peso.
¿Cómo se orientan las abejas?
Pourquoi les océans sont-ils salés ?
Décris la fabrication du fromage.
Comment mesure-t-on la vitesse du son ?
Pourquoi certaines plantes perdent-elles leurs feuilles ?
Explique le rôle des racines des arbres.
Warum leuchten die Sterne?
Wie funktioniert ein Kühlschrank?
Beschreibe die Entstehung von Kohle.
Was ist der Unterschied zwischen Wärme und Temperatur?
Wie finden Zugvögel ihren Weg?
なぜ海には波があるのですか？
火山の仕組みを説明してください。
電車はどうやって止まりますか？
月の満ち欠けについて教えてください。
花はなぜ色が違うのですか？
为什么夏天白天更长？
解释一下风力发电的原理。
竹子为什么长得很快？
地震是怎样形成的？
如何用望远镜观察星星？
لماذا تختلف ألوان الصخور؟
كيف يعمل المحرك الكهربائي؟
اشرح كيف تنبت البذور.
ما سبب اختلاف الفصول؟
كيف تتشكل الكثبان الرملية؟"""

FORMATS = """sensor_{i}.enabled = false;
<page id="{i}">pending</page>
C{i},west,approved
INSERT INTO queue VALUES ({i}, NULL);
channel[{i}].reset();
plot_{i}: unoccupied
| {i} | Bronze | 300 |
GET /v2/blocks/{i}/health
{"seq":{i},"color":"cyan"}
register_port({i}, READ_ONLY);
#define SLOT_{i} {i}
Item {i} — checked
node-{i}.local IN A 10.0.1.{i}
# Section {i}: Introduction
bench.run("sample-{i}")
assert buffer[{i}] == 0
[file_{i}] path=run/{i}
+ cell {i} = vacant
room_{i}: {{ state: locked }}
export KEY_{i}=demo
@case({i})
warehouse/{i}/flags/visible
<li>Chapter {i}</li>
{ "phase": "init", "step": {i} }
vertex {i} -> root;
print('row {i}')
add_test(NAME trial_{i} COMMAND test)
service-{i}: online
SET key:{i} inactive
// Test {i}: default parameters"""

CASES = {
    "code": [s + "\n" for s in CODE.splitlines()],
    "structured": [
        "".join(fmt.replace("{i}", str(i)) + "\n" for i in range(1, 6))
        for fmt in FORMATS.splitlines()
    ],
    "prose": PROSE.splitlines(),
    "language": [s + "\n" for s in LANGUAGE.splitlines()],
}
