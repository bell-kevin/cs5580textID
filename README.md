<a name="readme-top"></a>

#


## Regenerating figures and reports

Binary assets (plots, bigram diagrams, and intermediate JSON results) are not stored in the repository. Run the provided workflows to recreate them locally:

- `python part1_workflow.py` to generate the Part 1 projection, metrics JSON, and LaTeX report in `reports/`.
- `python part2_pipeline.py` to produce the Part 2 visualizations (including the Figure 9.2-style bigram graphic) and summary JSON in `reports/`.
- `python run_all_workflows.py` to run both parts back-to-back.

The scripts will download any needed Gutenberg texts automatically into `part1_data/` and `part2_data/`.


Skip To Content
Dashboard

    Kevin Bell
    Account

Dashboard
Courses
Groups
Calendar
Inbox
History
Kaltura
My Media

    Help


      


    CS 5580 ONL Fall 2025 24806Assignments 🎯 Assignment Introduction to Text Identification 

Fall 2025

    Home
    Announcements
    Modules
    Assignments
    Discussions
    Quizzes
    Grades
    15
    Syllabus
    Pages
    Files
    People
    Chat
    Starfish
    Course Evaluations
    Zoom
    Lucid (Whiteboard)
    VitalSource Course Materials
    Simple Syllabus
    Honorlock
    Student Resources

🎯 Assignment Introduction to Text Identification
🎯 Assignment Introduction to Text Identification
Due: Sun Nov 30, 2025 11:59pmDue: Sun Nov 30, 2025 11:59pm
Ungraded, 100 Possible Points100 Points Possible
Attempt
In Progress
NEXT UP: Submit Assignment
Unlimited Attempts Allowed
Introduction to Text Identification

You will make a report of your findings for text identification.

Part 1 is a known quantity - you will reproduce what I do in the book in chapter 9.

Part 2 is similar, but you will pick your own authors.

 
Part 1

You will use data from the following authors:

    Jules Verne (http://www.gutenberg.org/ebooks/author/60 )
    Jane Austen (http://www.gutenberg.org/ebooks/author/68 )
    L. Frank Baum (http://www.gutenberg.org/ebooks/author/42)

The following file is a zip of example books of the three authors: Training.zip

Download Training.zip

 
Part 1 Visualization:

The idea is to reproduce what I did in the book in Figure 9.1 on page 202.

Explain the steps and process and recreate Figure 9.1 (or something very similar) with the given data (Training.zip).

 

 
Part 1 Prediction:

Now you will use other books from the same authors and see how good the prediction is.

Using the above links (Jules Verne (http://www.gutenberg.org/ebooks/author/60 ), Jane Austen (http://www.gutenberg.org/ebooks/author/68 ), L. Frank Baum (http://www.gutenberg.org/ebooks/author/42 )) read in another book from each of the authors.

For example, after you train on the training set (Training.zip), you will use machine learning algorithms to test another book. For instance, after you train your algorithms, you read in another Jane Austen book that is not in the training set. How well did the machine learning algorithms perform?

You will use *at least* four algorithms for identifying the given text. The following are required:

    Naïve Bayes
    SVM (Support Vector Machine)

You will then use *at least* two other algorithms when identifying the text. At the end, you should have at least 4 distinct algorithms that you use.

Report the following:

    Which books did you test with? (You need at least one per author that is not in the training set.)
    How did the different algorithms perform? (For example, you read in another Jane Austen book, did the algorithms correctly predict that it is a Jane Austen book?)

For Part 1, you should get high accuracy. You will most likely get 100% accuracy (or close to it).

 
Part 2

Choose 6 different authors for Gutenberg that have at least five books each, and then repeat the process. (Four books for training and one book for predicting).

 
Part 2 Visualization

Using only four books for the authors that you chose, visualize the books (like in Figure 9.2).

Figure 9.2 in the textbook is not a scatter plot of authors; it depicts how every bigram (2-gram) is extracted from a single sentence, as shown below. Use this layout as the reference for what "Figure 9.2" means in the assignment text.

![Textbook Figure 9.2 showing all bigrams for one sentence](reports/figure_9_2.webp)

After you have visualized the authors, choose three authors that are most similar and three authors that are most different.

In other words, the "similar" authors have points in the visualization that overlap and are close together.

and "different" authors have points in the visualization that do NOT overlap and are far apart.

 

You may not get results that are too good. For example, you might find that all six authors are very similar or that they are all very different. Just work with what you have.
Part 2 Prediction - Similiar

Repeat "Part 1 Prediction" but use the new authors that are similar to each other. Use the same machine learning algorithms that you used in part 1.
Part 2 Prediction - Different

Repeat "Part 1 Prediction" but use the new authors that are different from each other. Use the same machine learning algorithms that you used in part 1.

Your results will vary based on which authors you choose.

Submission

Please upload your report, a PDF, by the due date.
Text Identification Rubric		
Text Identification Rubric
Criteria	Ratings	Pts
Part I Visualization - similar to Figure 9.2
	
20 pts
Full Marks
10 pts
Close, but something is wrong.
0 pts
No Marks
	
/ 20 pts
Part I Prediction - you report the name of the files, you report the ML algorithms, and you report your accuracies.
	
20 pts
Full Marks
10 pts
A few things are missing or your accuracy is just bad.
6 pts
Most details are missing.
0 pts
No Marks
	
/ 20 pts
Part 2 Visualization - similar to Figure 9.2
	
20 pts
Full Marks
10 pts
Close, but something is wrong.
0 pts
No Marks
	
/ 20 pts
Part 2 Prediction (Similar) - you report the name of the files, you report the ML algorithms, and you report your accuracies.
	
20 pts
All three correct.
13.33 pts
A few things are missing.
6.67 pts
Most details are missing.
0 pts
No Marks
	
/ 20 pts
Part 2 Prediction (Different) - you report the name of the files, you report the ML algorithms, and you report your accuracies.
	
20 pts
4 or more algorithms
10.4 pts
A few things are missing
5.6 pts
Most details are missing.
0 pts
1 algorithm
	
/ 20 pts
Total Points: 0

## Environment setup

Run the included helper to automatically install the Python dependencies required for the text identification examples:

```
python auto_install.py
```

Use `--dry-run` to see which libraries are missing before making changes, or point to a custom requirements file with
`--requirements path/to/requirements.txt`.

## Run everything at once

Trigger the Part 1 and Part 2 workflows back-to-back with a single command. The script produces the plots, JSON summaries, and
LaTeX source files but leaves PDF generation to you:

```
python run_all_workflows.py
```

The generated plots (for example, `reports/part1_training.png`) are ignored by Git so they are always built locally when you run
the workflow.

Use `--force-download` to refresh the Part 2 corpus or point to custom locations with `--part1-*` and `--part2-*` flags. Add
`--skip-part1` or `--skip-part2` if you only need one half of the workflow.

## Part 2 automation

Run the bundled pipeline to download six new Gutenberg authors (four books for training, one for testing each), build the visualization, and evaluate four classifiers on both similar and different author subsets:

```
python part2_pipeline.py
```

Outputs are written to `reports/` (plots and a JSON summary). Books are cached in `part2_data/`; re-run with `--force-download` to refresh the texts or pass custom `--data-dir`/`--report-dir` paths. The default authors and their book IDs are:

```
charles_dickens: 98, 580, 1392, 1400, 786
mark_twain: 76, 74, 3176, 245, 1837
oscar_wilde: 174, 1023, 20840, 14522, 778
arthur_conan_doyle: 1661, 2097, 244, 834, 108
h_g_wells: 36, 159, 5230, 105, 1599
louisa_may_alcott: 514, 34993, 37106, 34994, 3795
```

Choose a submission type
Drag a file here, or click to select a file to uploadDrag a file here, orChoose a file to uploadFile permitted: PDF
or
 
Alternative formats


--------------------------------------------------------------------------------------------------------------------------
== We're Using GitHub Under Protest ==

This project is currently hosted on GitHub.  This is not ideal; GitHub is a
proprietary, trade-secret system that is not Free and Open Souce Software
(FOSS).  We are deeply concerned about using a proprietary system like GitHub
to develop our FOSS project. I have a [website](https://bellKevin.me) where the
project contributors are actively discussing how we can move away from GitHub
in the long term.  We urge you to read about the [Give up GitHub](https://GiveUpGitHub.org) campaign 
from [the Software Freedom Conservancy](https://sfconservancy.org) to understand some of the reasons why GitHub is not 
a good place to host FOSS projects.

If you are a contributor who personally has already quit using GitHub, please
email me at **bellKevin@pm.me** for how to send us contributions without
using GitHub directly.

Any use of this project's code by GitHub Copilot, past or present, is done
without our permission.  We do not consent to GitHub's use of this project's
code in Copilot.

![Logo of the GiveUpGitHub campaign](https://sfconservancy.org/img/GiveUpGitHub.png)

## Automation notes

Plots (PNG files) are generated locally and ignored by version control. Run the workflows before compiling the LaTeX reports:

- `python part1_workflow.py`
- `python part2_pipeline.py`
- `python generate_assignment_report.py`

<p align="right"><a href="#readme-top">back to top</a></p>
