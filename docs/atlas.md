# Song facts

Spotify no longer gives new apps audio features or recommendations, and catalog search only matches
names. So Remi ships its own notes on 111,000 songs by 19,100 artists: what each one sounds like,
what it's about, and when people would play it. The files are plain text in
`src/remi_music/resources/`, so a wrong label is a one-line fix.

A mix from these notes needs no Spotify request, and usually no Deezer request either. Anything the
notes can't answer goes through live Deezer lookups and the [Balanced](ridge-study.md) ranker.

## How a request becomes a mix

1. **Read the request.** `names.py` finds artists, songs, films and playlists by name. `facets.py` reads
   the rest with the word lists below. "Slow 90s r&b for a rainy night, no Drake" becomes: style r&b,
   years 1990 to 1999, low energy, cues *rainy* and *night*, not Drake. The Heard row in the app shows
   the result.
2. **Score every song.** `match.py` gives each song points for each part of the request (see below) and
   drops songs that break a condition, such as an artist to leave out, a language or "no vocals".
3. **Pick songs that go together.** `mix.py` takes the best ones within your Discovery setting, with few
   songs per artist and no song twice. Then it looks at what the best picks have in common, and lets
   songs that stand out from the rest make way for ones that don't. Last comes the order, without jumps
   in energy.
4. **Optional: let a language model choose.** With an LLM configured, `editor.py` sends it the request and
   a shortlist of public song titles. It says what every song needs, names songs of its own, takes what the
   shortlist adds, and marks its weakest picks, which are used only to fill gaps. Songs it names must exist
   and respect the request's limits. It learns nothing about you: songs you already know are placed
   locally. If it fails, the local mix stays.

## The files

| File | What it holds | Example |
|---|---|---|
| `atlas.tsv` | One line per artist, followed by one per song | see below |
| `picks.tsv` | 20,600 lists of songs an expert would play, best first | `house` + `dancing` → song ids |
| `together.tsv` | For each artist, up to 24 others who share public playlists with them, and how close they are (1 to 9) | artist ids |
| `styles.tsv` | Names for a genre | `2 step` → uk garage |
| `schools.tsv` | 3,500 styles, scenes and eras, each defined by its artists | `bay area thrash` → Exodus, Testament, ... |
| `moments.tsv` | 740 everyday situations | `long run`, `half marathon` → running, uplifting |
| `phrases.tsv` | Other phrases and what they mean | `12 hour shift` → work, uplifting |
| `topics.tsv` | 2,100 subjects songs can be about | `being broke` → poverty, hardship, ... |
| `collections.tsv` | 810 films, shows, games, producers, instruments, duets and famous lists with their songs | `awesome mix` → Hooked on a Feeling, ... |
| `albums.tsv` | 3,300 well-known albums with their songs | `Rumours` → Dreams, The Chain, ... |
| `translations.tsv` | What people say in seven other languages | `para entrenar` → for a workout |

Genres, feelings and cues are defined in `vocab.py`. A cue such as *night drive* is a mix of the feelings
below, plus an energy range.

### Songs

Tab-separated. A line that starts with `@` is an artist: id, name, fans on Deezer, main language, voice
(`f`, `m`, `x` mixed, `i` instrumental), genres, related artists, other names, and letters for names that
also mean something else (`w` an everyday word, `t` one without its "The", `s` a sound or setting, which is
the artist only after "by" or "like"). A `~` before another name marks a nickname that is also an everyday
word (`~Stones`), `+` a member with songs of their own (`+Sting`), and `=` the member a band is named after.
The songs of that artist follow:

| Column | Example | Meaning |
|---|---|---|
| id | `916424` | Deezer track id |
| title | `Without Me` | |
| year | `2002` | first release |
| rank | `94` | popularity on Deezer, 0 to 100 |
| genres | `hip-hop 9,pop rap 6` | up to five genres, each with a digit: 9 is a textbook example, 7 clearly that genre, 5 a crossover, 3 only a tinge (`STRENGTH` in `atlas.py` turns 9, 7, 5 and 3 into 1, .84, .48 and .2) |
| sound | `768` | energy, positivity and danceability, 1 to 9 |
| feelings | `210…` | thirty digits from 0 to 9, in the order of `FEELINGS` in `vocab.py`: how gentle, sad, dark or hype it is, and how well it suits a party, a workout, a night drive or sleep |
| about | `fame,rebellion` | up to three subjects of the lyrics |
| flags | `E3` | `I` instrumental, `A` acoustic, `H` holiday, `K` for children, `V` other version, `E` explicit, `T` the song people mean by a title that several share, `N` one meant even when its title is all a request says, then how well the song was known when it was labeled (1 to 3), then `:es` if the language differs from the artist's |
| seconds | `290` | |
| album | `103248` | Deezer album id |
| credits | `Rihanna` | other performers the title doesn't name |
| suits | `!gIW` | situations it suits best among the artist's songs, as letters from `picks.py` |
| tempo | `112` | beats per minute, where Deezer knows it |

### Expert lists

A line of `picks.tsv` says what the list is for, then the songs that are just right, best first, and after
`|` the ones that come close. There are five kinds: a style and a situation (`house`, `dancing`), a song to
play similar songs to (its id), an artist (`@` and the id), a subject (`about`, `leaving home`) and an
everyday situation (`moment`, `long run`). A second, stricter pass graded the lists, and songs that only
seemed to fit were moved behind the bar or dropped. The first songs of a list count fully, later ones down
to 80%, and those behind the bar 50% down to 35%.

A list also vouches for the style of its songs. A song on a list of house songs may be played as house even
if its own labels say something else, but it then counts 70%: in graded mixes, 26% of the songs that only a
list called the style were misfits, against 6% of those whose own labels agreed.

In `topics.tsv`, a `+` before a name means it's a subject only after "songs about": "doors" is one there, and
a band everywhere else.

## How songs are scored

| Part | Weight | A song gets it when, or as far as |
|---|---:|---|
| set | 6.0 | it's from the film, game, producer or list asked for, or has the instrument |
| beside | 6.0 | experts would play it next to the song or artist named |
| genre | 5.8 | the genre or style asked for |
| reference | 5.7 | how alike it sounds to the songs or artists named |
| moment | 4.5 | it's on the experts' list for this everyday situation |
| artist | 3.9 | how close its artist is to them |
| mood | 3.7 | the feelings asked for |
| picked | 2.0 | it's on experts' lists for this style and mood |
| theme | 1.1 | what the lyrics are about |
| sound | 1.0 | energy, positivity and danceability |
| taste | 0.5 | you listen to the artist |
| popularity | 0.2 | it's well known |
| version | −0.6 | it's a remix, cover or live take nobody asked for |
| language | −0.7 | it's in a language this kind of request rarely expects |
| unwanted | −6.0 | it has a mood to leave out |

A song on experts' lists for the subject asked for ("songs about leaving home") gets up to 3.5 more for
*theme*. A minus sign means the part counts against a song. The weights were fitted on songs rated 0 to 3 for a few
hundred requests, with other requests held out, then checked against graded playlists. The "why" panel in
the app shows the parts for every song. How alike two songs are is learned too: from shared genres, feelings, years
and sound, weighted so that songs experts list next to each other come out close.

## Where it comes from

Titles, years, popularity, tempo, related artists and album ids are public Deezer metadata.
`together.tsv` is learned from 34,000 public Deezer playlists. The labels and expert lists were
written by a language model that knows the recordings by title and artist. It didn't listen to them. Nothing
here comes from Spotify or from anyone's listening history.

Expect some mistakes, most often for lesser-known songs. New releases are missing until the table is
extended. Artists that aren't in it are placed by looking up who they are related to.

Tried and left out, because they didn't help on held-out requests: mood hints from playlist titles, a
separate weight per situation, and describing a situation by the average feel of its list.

## Changing it

- Wrong label, year or language: edit the song's line.
- A phrase Remi should understand: add a line to `phrases.tsv`, to `moments.tsv` for a situation, or to
  `styles.tsv` for a genre.
- A film, game or producer: add a block to `collections.tsv`.

Then run `pytest tests/test_atlas.py tests/test_picks.py`, which check that every line can be read and every
label exists.

Set `REMI_ATLAS=off` to use live lookups only, and `LLM_EDIT=off` to keep a configured LLM from choosing
songs.
