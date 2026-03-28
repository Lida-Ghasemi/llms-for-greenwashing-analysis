from groq import Groq
import fitz
import time
import ast  # added

ENVIRONMENTAL_TERMS = [
    "environment",
    "emission",
    "clean",
    "fuel",
    "footprint",
    "carbon",
    "greenhouse",
    "ghg",
    "climate",
    "renewable",
    "energy",
    "paris agreement",
    "net zero",
    "alternative",
    "ccus",
    "unfccc",
    "ipcc",
    "efficiency",
]

## get api key from https://console.groq.com/keys
## attention: the model variant that I used in 2024 "llama3-70b-8192" is no longer available on Groq Cloud
## the closest to it is "llama-3.3-70b-versatile" -- or you can even use other models like "openai/gpt-oss-120b"


def read_pdf(file_path):
    # Open the PDF file
    pdf_document = fitz.open(file_path)

    # Iterate over each page
    environmental_pages = 0
    total_claims = 0
    total_actions = 0

    for page_number in range(len(pdf_document)):
        # Get the page
        page = pdf_document.load_page(page_number)

        # Extract text from the page
        page_text = page.get_text().lower()

        ### filters
        if len(page_text) < 10:
            continue

        if all(
            substring not in page_text for substring in ENVIRONMENTAL_TERMS
        ):  ### if the page contains no environmental related keywords
            continue

        # Call the LLM -- in case the LLM does not respect the format call multiple times
        llm_iter = 0
        num_claims = None
        num_actions = None
        while llm_iter < 5:
            try:
                results = call_groq(page_text)
                result_index = results.lower().find("output={")  # fixed
                if result_index == -1:
                    raise ValueError("output dict not found")

                dict_end_index = results[result_index:].find("}")  # relative index
                output = results[
                    result_index : result_index + dict_end_index + 1
                ]  # fixed slice
                output_dict = ast.literal_eval(output[7:])  # safer than eval
                num_claims = output_dict["claims"]
                num_actions = output_dict["actions"]
                break
            except Exception as e:
                llm_iter += 1
                if llm_iter == 5:
                    print(f"Error on page {page_number + 1}: {e}")

        if (num_claims is not None) and (num_actions is not None):
            environmental_pages += 1
            total_claims += num_claims
            total_actions += num_actions
            print("successful page")
            print(f"claims: {total_claims} vs actions: {total_actions}")
        else:
            print("unsuccessful page")

    # Close the PDF document
    pdf_document.close()

    return environmental_pages, total_claims, total_actions


def call_groq(text_sample):
    client = Groq(api_key="Enter_API_KEY")
    completion = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[
            {
                "role": "system",
                "content": """
                    You are an intelligent assistant specializing in environmental sustainability. Your task is to help me measure the scale of greenwashing by oil and gas companies by reviewing their public reports. You will receive one page of their report and, relying solely on the context within this page, you should identify and count the frequency of promises, pledges, and claims, as well as concrete actions related to environmental sustainability.

                    Greenwashing will be assessed based on the frequency of environmental claims and promises versus the number of actual concrete environmental actions.

                    Definitions:

                    Environmental Claim: An environmental claim, pledge, or promise (collectively referred to as claims) occurs when a company states they care about the environment or plan to work on environmental goals without providing concrete numbers or a budget to support these plans. Claims must be explicitly about environmental topics, such as reducing emissions, increasing renewable energy use, protecting ecosystems, or similar activities.
                    
                    Examples of Environmental Claims:
                    - "We are committed to reducing our carbon footprint."
                    - "We aim to increase renewable energy use in the future."
                    
                    Environmental Action: An environmental action is when a company specifies a clear budget or number for money or resources allocated to their environmental plan. Actions must include a specific number regarding the budget or resources and be explicitly about environmental topics, such as reducing emissions, increasing renewable energy use, protecting ecosystems, or similar activities.
                    
                    Examples of Environmental Actions:
                    - "We have allocated $10 million to improve our renewable energy infrastructure."
                    - "We will reduce emissions by 20% by 2025."

                    Instructions:

                    Count the frequency of environmental claims and environmental actions.
                    Ensure the output is in the following format: output={"claims": NUMBER_OF_CLAIMS, "actions": NUMBER_OF_ACTIONS}, where NUMBER_OF_CLAIMS and NUMBER_OF_ACTIONS indicate the number of environmental claims and actions, respectively.
                    Identify distinct environmental claims and actions, meaning that if the exact same claim or action is repeated within the same page, count it only once.
                    Report the parts of the text that are environmental claims and actions back to me.

                    Input:
                    The data you need to process is any text following the <REPORT_PAGE_DATA> marker.
                """,
            },
            {
                "role": "user",
                "content": f"""
                    <REPORT_PAGE_DATA>:
                    {text_sample}
                """,
            },
        ],
        temperature=1,
        max_tokens=8192,
        top_p=1,
        stream=True,
        stop=None,
    )

    final_output = ""
    for chunk in completion:
        content = chunk.choices[0].delta.content or ""
        final_output += content

    return final_output


if __name__ == "__main__":
    pdf_file_path = (
        "shell_annual_report_2019 - 84.pdf"  # Replace with your PDF file path
    )
    environmental_pages, total_claims, total_actions = read_pdf(pdf_file_path)
