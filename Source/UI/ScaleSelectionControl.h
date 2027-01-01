#pragma once

#include "../JuceHeader.h"
#include "../Models/Project.h"
#include "../Utils/Localization.h"
#include "Components/StyledWidgets.h"
#include <functional>
#include <memory>
#include <optional>

class CustomScalePanel;

class ScaleSelectionControl : public CompactSelectionButton
{
public:
    ScaleSelectionControl();

    void setProject(Project* projectToUse);
    void showPopup();
    void setProjectKeyScope(bool value) { projectKeyScope = value; refreshLabel(); }
    Project* getProject() const { return project; }
    void setScaleRoot(int rootNote);
    void setScaleMode(ScaleMode mode);
    int getPreferredWidth() const;

    std::function<void(int)> onScaleRootChanged;
    std::function<void(ScaleMode)> onScaleModeChanged;
    std::function<void(std::optional<int>)> onScaleRootPreviewChanged;
    std::function<void(std::optional<ScaleMode>)> onScaleModePreviewChanged;
    std::function<void()> onPreferredWidthChanged;
    std::function<void()> onTuningChanged; // the project's master tuning or scale tuning

    /** The notes of a scale of the user's own, over the root: switched on and off, heard by the macros at once. */
    void showCustomScale();
    std::unique_ptr<CustomScalePanel> makeCustomScalePanel();

    void previewScaleRoot(std::optional<int> rootNote);
    void previewScaleMode(std::optional<ScaleMode> mode);

    /** Re-reads the scale name after a language change. */
    void refreshLocalisedText();

private:
    void refreshLabel();
    void setMasterTuning(int hz);
    void tuningChanged();
    void setScaleTuning(ScaleTuning tuning);

    Project* project = nullptr;
    bool projectKeyScope = false;

    LocalisationWatcher languageWatcher{[this] { refreshLocalisedText(); }};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ScaleSelectionControl)
};
