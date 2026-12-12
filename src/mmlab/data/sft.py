import torch 
from mmlab.data.scienceqa import build_messages

def build_sft_messages(sample):

    messages = build_messages(
        sample,
        use_image=True,
    )

    answer = chr(ord("A") + sample["answer"])

    messages.append(
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": answer,
                }
            ],
        }
    )

    return messages

class SFTCollator:

    def __init__(self,processor):

        self.processor = processor

        # Right padding for training
        self.processor.tokenizer.padding_side = "right"

    def __call__(self,samples):

        prompt_messages = [
            build_messages(s,use_image=True)
            for s in samples
        ]

        full_messages = [
            build_sft_messages(s)
            for s in samples
        ]

        # 1. Process prompts without answers
        prompts = self.processor.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )

        # 2. Process complete conversations
        inputs = self.processor.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )

        input_ids = inputs["input_ids"]

        labels = torch.full_like(
            input_ids,
            fill_value=-100,
        )

        eos_id = self.processor.tokenizer.eos_token_id

        # 3. Construct assistant-only labels
        for i in range(len(samples)):

            prompt_length = (
                prompts["attention_mask"][i]
                .sum().item()
            )

            full_length = (
                inputs["attention_mask"][i]
                .sum().item()
            )

            prompt_ids = (
                prompts["input_ids"][i,:prompt_length]
            )

            full_ids = input_ids[i,:full_length]

            if not torch.equal(
                full_ids[:prompt_length],
                prompt_ids,
            ):
                raise ValueError(
                    "Prompt tokens do not match "
                    "the full conversation prefix"
                )

            # Find the assistant's end-of-answer token
            suffix = full_ids[prompt_length:]

            eos_positions = (
                suffix == eos_id
            ).nonzero(as_tuple=True)[0]

            if eos_positions.numel() == 0:

                raise ValueError(
                    "Missing assistant EOS token"
                )

            end = (
                prompt_length 
                + eos_positions[0].item()
                + 1
            )

            # Supervise the answer and EOS
            labels[i,prompt_length:end] = (
                input_ids[i,prompt_length:end]
            )

        inputs["labels"] = labels

        return inputs