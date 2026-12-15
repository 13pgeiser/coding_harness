1. Add command line parameter "--prompt". If the parameter is not given,
then expect the work in task.md like currently.
2. The first lines of the prompt should contain (brackets to replaced by
 meaninful information):
- You are <model discovered, see --model> a software engineering agent
  with <list of supported tools. Mention timeouts, range support or limits>.
- The current directory is <os.getcwd()>
- Read AGENTS.md if it exists.
Finish by either the given prompt from "--prompt" or by
the string "Implement task.md."
3. Put a short description and document the parameters in README.md

Update AGENTS.md, commit your changes when you're done.
