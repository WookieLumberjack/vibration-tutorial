[Contents](../README.md#contents)

# The window

| Area | What it holds |
|---|---|
| **Top** | The run bar: *Pages* (the course list, shown or folded away), *Previous*, the page's number and *Next*, then, with the list folded away, the page's name in bold (its group in the tooltip); *Start* / *Pause*, *Reset* and *Defaults*; *Hold curves* and *Clear held*; *Theme* and *Size*; *Keys*, *Notes* and *Practice* |
| **Left** | The course list: *Path* over it, then the 11 groups of pages, the group showing opened. A group's header counts its pages done, and ticks itself once all are; a page is ticked once its goals are met (each goal's Thing to try tried and its problem solved) |
| **Middle** | The page: its controls on the left (the system, then *Things to try*), its body running live with its plots in the center, and its tabs on the right |

The pages are grouped in the order they are meant to be read, each using only ideas from the pages before it.
Ctrl+PgDown and Ctrl+PgUp (or *Next* and *Previous*) go to the next or previous page, Ctrl+Shift+PgDown and
Ctrl+Shift+PgUp to the next or previous group, and Ctrl+1 to Ctrl+9 to the first nine groups (on a Mac, ⌘ for Ctrl).
A group opens at the page it last showed. *Keys* lists every key, with the app's version.

The first time a page shows, a strip over it says what the page builds on and offers its first goal, with *Try it*
to pick that goal's Thing to try, as picking it in *Things to try* does (asking its prediction first, once you've
played). F1 opens the page's notes. Once every page of a group is done, a strip offers the
group's recap and *Review*, a round of the group's problems mixed together; afterward, *Recap* inside the group in the
course list puts it up again, and the notes' Contents fold each group's recap under its pages. *Path*, over the
course list, follows one of the shorter paths instead of the whole course: *Previous* and *Next* step along its
pages, the page's number counts them, the pages off it are muted, and a group recaps once its pages on the path are
done. Once the whole path is done, a strip says so and offers a *Review* of its problems. The theme, the size, the
path, the pages you've
seen, the Things to try you've tried and the problems you've solved are kept between runs.

## The notes

**Notes** (F1) opens the page's notes in your web browser. They are HTML files in the `notes` folder that comes
with the app, so keep that folder beside the app when you unpack it. The app serves them to the browser from this
computer only (127.0.0.1); the README's [What it does on your computer](../README.md#what-it-does-on-your-computer)
says how, and how to turn it off (`"serve_notes": false` in the settings, or `--no-notes-server`), when they open
as files. Each page's notes start with what to read first and link back to the sections the page
builds on. They end with *Things to try*, *What to take away*, a table of the page's symbols, books to read
further, and questions to check yourself. The first page's notes open with *Start here*: the map of the course,
five shorter *paths* through it (Essentials, Testing, Rotating machinery, Vibration environments, Structural models:
each with every page its pages build on, and each one *Path* can follow), *How a page works*, and the keys.

A page's notes open with *On this page you'll*: two or three goals, each with two links. *Try it* brings the app
forward with that goal's Thing to try picked (its prediction asked first, if it has one and you've played), and
*Practice it* opens its problem in the Practice window. Use the browser's own tools to search the notes (Ctrl+F), to
go back and forward, and to make the text larger.

## Things to try, Practice and challenges

Most pages' *Things to try* are one click: pick one from the box under the page's controls and the page sets itself
up and starts. ◂ and ▸ beside the box, or Alt+PgUp and Alt+PgDown, step through them. Some ask you to predict
first, after you've played with the page: the question and its choices show in the box, the page sets up once
you've picked one (or pressed *Just run it*), and the verdict shows above the note that explains it.

The **Practice** window (Ctrl+F2) asks every page's problems with new numbers each time:

- The box above its list filters it by page or problem.
- *Next unsolved* goes on to the next problem you haven't solved, in the course's order.
- A wrong number says if it's out by one of the usual slips; a wrong choice says why it's wrong.
- *Hint* links to the notes' section the problem draws on.
- A spec (settings that meet some requirements, such as an isolation at a speed) is answered on the page: tune its
  controls, and *Check* lists each requirement, met or not.
- *Follow the page* turns the list to each page you turn to, and *Review*, beside a group's name, asks a round of
  that group's problems.

Vibration isolation and the Rotor builder also have a *Challenge* box under their Things to try: their specs, checked
live as you tune. Pick one and the page sets up where it starts. As you tune, each requirement is ticked or crossed
with what the page has now, and once all are met it counts as solved, as in the Practice window. *Start over* sets
it up again, and *New numbers* asks it afresh.

## The motion

The run bar's **Start** / **Pause** (Space) runs whatever the page can run, and **Reset** takes it back to the start.
A page that simulates a response opens at rest and waits for *Start*; picking a Thing to try starts it, and changing
a control neither starts nor stops it. Where the page asks for something other than its motion, the run bar says
what Start runs ("Build H"); at rest, it ends on a note of how to set the page going.

The body is drawn on the page, moving as it runs, with its forces in a free-body diagram beside it. Drag a body's
grips (its mass, spring and damper) while it runs, and the motion carries on from the change. Drag the body itself and
let go to pluck it. Holding **P** pulls it out instead, and letting go plucks it. Paused, a page that simulates as it runs
shows a cursor on its time plots: drag it back to see the motion as it was then, and *Start* carries on from where it
paused.

## A plot's data

Right-click a plot for its menu:

- **Copy data as CSV** puts its curves on the clipboard, to paste into a spreadsheet.
- **Save data as CSV** writes them to a file, an x and a y column for each curve.
- **Save image as PNG** saves the plot as it shows. Both files go to your Downloads folder (your home folder
  without one), named after the plot, and the run bar says where.
- **Hold these curves** keeps a gray copy of what the plot shows behind it: change a control and compare the new
  curves with the held ones. **Clear held curves** takes them off, as *Defaults* does.

**Hold curves** on the run bar (H) holds every plot the page shows at once, and **Clear held** (Shift+H) takes them
all off. The Frame builder's canvas keeps its own right-click, which edits it.

A line or a dot on a plot can often be dragged, and the page's box follows the drag, and the drag the box. Some
examples are the running speed on Vibration isolation's transmissibility, the time step on Numerical integration's
plots, the frequency on the Continuous systems' dispersion and the Frame builder's response, the band's edges on
Random vibration's PSD, and a pole along Active control's root locus.

## Themes

*Theme* switches the whole app between **Light**, **Dark**, **Solarized**, **Nord** and **Projector**, live, without
resetting the run. **Projector** is Light with every line twice as wide and every marker 40 % larger, which a
projector's washed-out picture needs. Pair it with a larger *Size*, below. Each theme has its own palettes for the
masses, modes and substructures, chosen so every curve, label and table entry stays legible on its background. The
notes open in the theme the app shows.

![Dark theme: a harmonic force tuned to mode 2, plotted in modal coordinates, with non-proportional damping](images/dark_theme.png)

## Size, for presenting

*Size* draws the whole app larger, for a projector or a TV across the room: **125 %**, **150 %** or **200 %**, or a
step at a time with **Ctrl+=** and **Ctrl+-** (**Ctrl+0** puts it back to 100 %). Text, lines, markers, plots and
bodies all grow together, at once. A page at a larger size has less room: fold its panes away (F5, below) to give its
plots the width.

On a large screen the page's plots take the window's height, and the right-hand tabs can be dragged wider by their
edge, up to nearly half the window (on a 1280 px screen, each page's own limit).

**F5** (*Present*) folds every page's side panes away. Press it once to fold the controls (the plots take their
room), again to fold the right-hand tabs too (the body and its plots take the whole width), and once more to bring
them all back. The course list folds away while presenting, and *Show panes* in the run bar brings every pane back.
Presenting lasts for the session: the app always opens with every pane. With the controls folded away, **Alt+PgDown**
and **Alt+PgUp** still step through the page's *Things to try*.

**F6** puts a pointer on the page: a large dot in the force color follows the mouse, and clicks still reach the page
under it. **F7** is ink: drag to draw on the page (the page's own grips wait), and F7 again gives the mouse back with
the ink left showing. **Esc** clears the ink and turns both off; another page clears the ink too.

## Defaults

*Defaults* (Ctrl+R) puts the page showing back as it first opened:

- every control as it was, and *Things to try* back at its prompt;
- the motion at rest, waiting for *Start*;
- the held curves taken off.

A page that shows the chain puts back the chain it opened with too, on the Simulation page and every other page that
shows it. The tab you're on stays.

---

[Contents](../README.md#contents)
