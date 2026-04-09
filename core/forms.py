# project/NEWS/core/forms.py

from django import forms


class AnalysisForm(forms.Form):
    # This corresponds to the radio buttons in your template
    INPUT_CHOICES = [
        ("link", "URL"),  # <-- CHANGED from 'url' to 'link'
        ("text", "Text"),
        ("image", "Image"),
    ]
    input_type = forms.ChoiceField(choices=INPUT_CHOICES, widget=forms.HiddenInput())

    # Fields for each input type
    url = forms.URLField(required=False)
    text_input = forms.CharField(widget=forms.Textarea, required=False)
    image_file = forms.ImageField(
        required=False
    )  # ImageField validates that it's a real image

    def clean(self):
        cleaned_data = super().clean()
        input_type = cleaned_data.get("input_type")

        if input_type == "link" and not cleaned_data.get(
            "url"
        ):  # <-- CHANGED from 'url'
            raise forms.ValidationError("Please provide a URL.", code="url_missing")

        if input_type == "text" and not cleaned_data.get("text_input"):
            raise forms.ValidationError(
                "Please provide text to analyze.", code="text_missing"
            )

        if input_type == "image" and not cleaned_data.get("image_file"):
            raise forms.ValidationError("Please upload an image.", code="image_missing")

        return cleaned_data
