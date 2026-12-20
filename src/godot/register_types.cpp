#include "register_types.hpp"

#include "xpbd_cloth_node.hpp"
#include "xpbd_destructible_node.hpp"
#include "xpbd_destruction_node.hpp"
#include "xpbd_fluid_node.hpp"
#include "xpbd_jiggle_node.hpp"
#include "xpbd_guided_chain.hpp"
#include "xpbd_pose_batch.hpp"
#include "xpbd_pose_clip.hpp"
#include "xpbd_pose_rig.hpp"
#include "xpbd_ragdoll_node.hpp"
#include "xpbd_rope_node.hpp"
#include "xpbd_softbody_node.hpp"
#include "xpbd_world.hpp"

#include <gdextension_interface.h>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

using namespace godot;

void initialize_xpbd_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
    GDREGISTER_CLASS(xpbd::XPBDWorld3D);
    GDREGISTER_CLASS(xpbd::XPBDCloth3D);
    GDREGISTER_CLASS(xpbd::XPBDRope3D);
    GDREGISTER_CLASS(xpbd::XPBDDestructibleMesh3D);
    GDREGISTER_CLASS(xpbd::XPBDDebrisPool3D);
    GDREGISTER_CLASS(xpbd::XPBDDestructibleStructure3D);
    GDREGISTER_CLASS(xpbd::XPBDFluid3D);
    GDREGISTER_CLASS(xpbd::XPBDSkeletonJiggle3D);
    GDREGISTER_CLASS(xpbd::XPBDSoftBody3D);
    GDREGISTER_CLASS(xpbd::XPBDRagdoll3D);
    GDREGISTER_CLASS(xpbd::XPBDPoseClip);
    GDREGISTER_CLASS(xpbd::XPBDPoseRig);
    GDREGISTER_CLASS(xpbd::XPBDPoseBatch);
    GDREGISTER_CLASS(xpbd::XPBDGuidedChain);
}

void uninitialize_xpbd_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
}

extern "C" {
GDExtensionBool GDE_EXPORT xpbd_physics_library_init(
    GDExtensionInterfaceGetProcAddress p_get_proc_address,
    const GDExtensionClassLibraryPtr p_library,
    GDExtensionInitialization* r_initialization
) {
    godot::GDExtensionBinding::InitObject init_obj(p_get_proc_address, p_library, r_initialization);
    init_obj.register_initializer(initialize_xpbd_module);
    init_obj.register_terminator(uninitialize_xpbd_module);
    init_obj.set_minimum_library_initialization_level(MODULE_INITIALIZATION_LEVEL_SCENE);
    return init_obj.init();
}
}
