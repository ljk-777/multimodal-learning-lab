import inspect 

from PIL import Image
from transformers import AutoConfig,AutoProcessor

from transformers.models.qwen3_vl import (
    modeling_qwen3_vl as qwen,
)

def main():

    model_name = "Qwen/Qwen3-VL-2B-Instruct"

    config = AutoConfig.from_pretrained(model_name)
    processor = AutoProcessor.from_pretrained(model_name)

    #Create a lightweight example image
    image = Image.new(
        "RGB",(224,224),color="red"
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": "What color is this image?",
                },
            ],
        }
    ]

    #1.COnstruct chat prompt
    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\n--- Chat Template ---")
    print(prompt)

    #2.Multimodal preprocessing 
    inputs = processor(
        text=[prompt],
        images=[image],
        return_tensors="pt",
    )

    print("\n--- Model Inputs ---")

    #Inspect visual tokens
    grid = inputs["image_grid_thw"]

    num_patches = grid.prod(dim=1).sum().item()

    merge_size = config.vision_config.spatial_merge_size

    expected_visual_tokens = (
        num_patches // merge_size**2
    )

    actual_visual_tokens = (
        inputs["input_ids"] == config.image_token_id
    ).sum().item()

    print("\n--- Visual Token Analysis ---")
    print("Image size:", image.size)
    print("Image grid:", grid)
    print("Raw patches:", num_patches)
    print("Expected visual tokens:", expected_visual_tokens)
    print("Actual visual tokens:", actual_visual_tokens)

    assert expected_visual_tokens == actual_visual_tokens

    #4.Inspect local model source code 
    print("\n--- Patch Embedding Source ---")
    print(inspect.getsource(
        qwen.Qwen3VLVisionPatchEmbed.forward
    ))

    print("\n--- Patch Merger Source ---")
    print(inspect.getsource(
        qwen.Qwen3VLVisionPatchMerger
    ))

    print("\nProcessor inspection: SUCCESS")


if __name__ == "__main__":
    main()

