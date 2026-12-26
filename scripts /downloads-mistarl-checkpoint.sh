#!/usr/bin/env bash

pip install -U huggingface_hub

hf download mistralai/Mistral-7B-Instruct-v0.2 config.json tokenizer.json model.safetensors.index.json model-00001-of-00003.safetensors model-00002-of-00003.safetensors model-00003-of-00003.safetensors --local-dir ./checkpoint